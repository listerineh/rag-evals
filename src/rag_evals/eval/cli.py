"""rag-eval: ingest SciFact and measure retrieval and answer quality.

rag-eval ingest                      download SciFact and index it (local embeddings, no API cost)
rag-eval retrieval                   recall@k / MRR / latency for lexical, vector and hybrid (no API cost)
rag-eval tune-rrf                    pick the RRF lexical weight on the TRAIN split (no API cost)
rag-eval answers --n 50 --yes        answers + judge on a fixed sample (calls the Claude API, costs money)
"""

import argparse
import asyncio
import json
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_evals.api import build_service
from rag_evals.config import get_settings
from rag_evals.db import make_engine, make_sessionmaker
from rag_evals.eval import metrics, scifact
from rag_evals.eval.judge import ClaudeJudge
from rag_evals.retrieval import Mode
from rag_evals.schemas import DocumentIn

DATA_DIR = Path("data")
RESULTS_DIR = Path("eval/results")
CHUNKS_PER_QUERY = 30  # enough chunks to fill top-10 distinct documents


def _environment() -> dict[str, str]:
    s = get_settings()
    return {
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "embedding_model": s.embedding_model,
        "answer_model": s.answer_model,
        "answer_effort": s.answer_effort,
        "chunk_tokens": str(s.chunk_tokens),
        "chunk_overlap": str(s.chunk_overlap),
        "top_k": str(s.top_k),
        "rrf_k": str(s.rrf_k),
        "rrf_lexical_weight": str(s.rrf_lexical_weight),
    }


def _write(name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}-{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


async def cmd_ingest(limit: int | None, batch: int) -> None:
    corpus = scifact.load(scifact.download(DATA_DIR))
    settings = get_settings()
    service = build_service(settings)
    engine = make_engine(settings.database_url)
    sm = make_sessionmaker(engine)
    items = list(corpus.docs.items())[:limit]
    t0 = time.perf_counter()
    total_chunks = 0
    for start in range(0, len(items), batch):
        docs = [DocumentIn(external_id=i, title=t, text=x) for i, (t, x) in items[start : start + batch]]
        async with sm() as s:
            _, n = await service.ingest(s, docs)
        total_chunks += n
        print(f"ingested {start + len(docs)}/{len(items)}", flush=True)
    elapsed = time.perf_counter() - t0
    await engine.dispose()
    path = _write(
        "ingest",
        {"env": _environment(), "documents": len(items), "chunks": total_chunks, "seconds": round(elapsed, 1)},
    )
    print(f"{len(items)} docs, {total_chunks} chunks in {elapsed:.1f}s -> {path}")


@dataclass
class ModeReport:
    mode: str
    queries: int
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    latency_ms_p50: float
    latency_ms_p95: float
    per_query: list[dict[str, Any]] = field(default_factory=list)


async def cmd_retrieval(limit: int | None) -> None:
    corpus = scifact.load(scifact.download(DATA_DIR))
    settings = get_settings()
    service = build_service(settings)
    engine = make_engine(settings.database_url)
    sm = make_sessionmaker(engine)
    qids = sorted(corpus.qrels)[:limit]
    reports: list[ModeReport] = []
    async with sm() as s:
        await service.search(s, "warm up", 5, Mode.HYBRID)  # load ONNX model, warm pool
        for mode in Mode:
            rows: list[dict[str, Any]] = []
            for qid in qids:
                t0 = time.perf_counter()
                hits = await service.search(s, corpus.queries[qid], CHUNKS_PER_QUERY, mode)
                ms = (time.perf_counter() - t0) * 1000
                docs = metrics.dedupe_in_order(h.document_external_id for h in hits)
                rel = corpus.qrels[qid]
                rows.append(
                    {
                        "qid": qid,
                        "ms": round(ms, 2),
                        "r5": metrics.recall_at_k(docs, rel, 5),
                        "r10": metrics.recall_at_k(docs, rel, 10),
                        "mrr10": metrics.mrr_at_k(docs, rel, 10),
                    }
                )
            lat = [r["ms"] for r in rows]
            reports.append(
                ModeReport(
                    mode=mode.value,
                    queries=len(rows),
                    recall_at_5=round(metrics.mean(r["r5"] for r in rows), 4),
                    recall_at_10=round(metrics.mean(r["r10"] for r in rows), 4),
                    mrr_at_10=round(metrics.mean(r["mrr10"] for r in rows), 4),
                    latency_ms_p50=round(metrics.percentile(lat, 50), 2),
                    latency_ms_p95=round(metrics.percentile(lat, 95), 2),
                    per_query=rows,
                )
            )
    await engine.dispose()
    path = _write("retrieval", {"env": _environment(), "modes": [asdict(r) for r in reports]})
    print("| mode | recall@5 | recall@10 | MRR@10 | p50 ms | p95 ms |\n|---|---|---|---|---|---|")
    for r in reports:
        print(
            f"| {r.mode} | {r.recall_at_5:.3f} | {r.recall_at_10:.3f} | {r.mrr_at_10:.3f} "
            f"| {r.latency_ms_p50:.1f} | {r.latency_ms_p95:.1f} |"
        )
    print(f"-> {path}")


TUNE_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)


async def cmd_tune_rrf(limit: int | None) -> None:
    """Sweep the lexical weight on SciFact's train split (809 claims, disjoint from test)."""
    corpus = scifact.load(scifact.download(DATA_DIR, splits=("train",)), split="train")
    settings = get_settings()
    service = build_service(settings)
    retriever = service.retriever
    engine = make_engine(settings.database_url)
    sm = make_sessionmaker(engine)
    qids = sorted(corpus.qrels)[:limit]
    per_query: list[tuple[str, list[int], list[int]]] = []
    doc_of: dict[int, str] = {}
    async with sm() as s:
        for qid in qids:
            lex, vec = await retriever.candidates(s, corpus.queries[qid])
            per_query.append((qid, lex, vec))
            missing = [c for c in {*lex, *vec} if c not in doc_of]
            doc_of.update(await retriever.document_ids(s, missing))
    await engine.dispose()

    grid: list[dict[str, float]] = []
    for w in TUNE_GRID:
        r10, mrr = [], []
        for qid, lex, vec in per_query:
            fused = retriever.fuse(lex, vec, lexical_weight=w)[:CHUNKS_PER_QUERY]
            docs = metrics.dedupe_in_order(doc_of[c] for c, _ in fused)
            r10.append(metrics.recall_at_k(docs, corpus.qrels[qid], 10))
            mrr.append(metrics.mrr_at_k(docs, corpus.qrels[qid], 10))
        grid.append(
            {"lexical_weight": w, "recall_at_10": round(metrics.mean(r10), 4), "mrr_at_10": round(metrics.mean(mrr), 4)}
        )
    best = max(grid, key=lambda g: (g["recall_at_10"], g["mrr_at_10"]))
    path = _write(
        "tune-rrf", {"env": _environment(), "split": "train", "queries": len(qids), "grid": grid, "best": best}
    )
    print("| lexical weight | recall@10 | MRR@10 |\n|---|---|---|")
    for g in grid:
        mark = "  <- best" if g is best else ""
        print(f"| {g['lexical_weight']} | {g['recall_at_10']:.3f} | {g['mrr_at_10']:.3f} |{mark}")
    print(f"train queries: {len(qids)}")
    print(f"evaluate on test with: RAG_RRF_LEXICAL_WEIGHT={best['lexical_weight']} uv run rag-eval retrieval")
    print(f"-> {path}")


async def cmd_answers(n: int, seed: int, judge_model: str) -> None:
    corpus = scifact.load(scifact.download(DATA_DIR))
    settings = get_settings()
    service = build_service(settings)
    judge = ClaudeJudge(judge_model)
    engine = make_engine(settings.database_url)
    sm = make_sessionmaker(engine)
    qids = random.Random(seed).sample(sorted(corpus.qrels), n)
    rows: list[dict[str, Any]] = []
    async with sm() as s:
        for i, qid in enumerate(qids, start=1):
            q = corpus.queries[qid]
            t0 = time.perf_counter()
            res = await service.ask(s, q)
            ask_ms = (time.perf_counter() - t0) * 1000
            verdict = await judge.judge(q, res.answer.text, res.hits)
            by_source = {h.source: h.document_external_id for h in res.hits}
            cited_docs = [by_source[c.source] for c in res.answer.citations if c.source in by_source]
            rows.append(
                {
                    "qid": qid,
                    "question": q,
                    "answer": res.answer.text,
                    "cited_docs": sorted(set(cited_docs)),
                    "relevant_docs": sorted(corpus.qrels[qid]),
                    "citation_precision": metrics.citation_precision(cited_docs, corpus.qrels[qid]),
                    "faithfulness": verdict.faithfulness,
                    "claims": verdict.total,
                    "answer_refused": res.answer.refused,
                    "judge_refused": verdict.refused,
                    "judge_model": verdict.model,
                    "answer_cost_usd": res.answer.cost_usd,
                    "judge_cost_usd": verdict.cost_usd,
                    "answer_tokens_in": res.answer.usage.input_tokens,
                    "answer_tokens_out": res.answer.usage.output_tokens,
                    "ask_ms": round(ask_ms, 1),
                    "retrieval_ms": round(res.retrieval_ms, 1),
                }
            )
            print(f"{i}/{n} faithfulness={verdict.faithfulness} cost=${res.answer.cost_usd:.5f}", flush=True)
    await engine.dispose()

    faith = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    cprec = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    latencies = [r["ask_ms"] for r in rows]
    summary = {
        "questions": len(rows),
        "faithfulness_mean": round(metrics.mean(faith), 4),
        "faithfulness_scored": len(faith),
        "citation_precision_mean": round(metrics.mean(cprec), 4),
        "answers_with_citations": len(cprec),
        "answer_cost_usd_per_question": round(metrics.mean(r["answer_cost_usd"] for r in rows), 6),
        "judge_cost_usd_per_question": round(metrics.mean(r["judge_cost_usd"] for r in rows), 6),
        "answer_cost_usd_total": round(sum(r["answer_cost_usd"] for r in rows), 4),
        "judge_cost_usd_total": round(sum(r["judge_cost_usd"] for r in rows), 4),
        "ask_ms_p50": round(metrics.percentile(latencies, 50), 1),
        "ask_ms_p95": round(metrics.percentile(latencies, 95), 1),
        "answer_refusals": sum(r["answer_refused"] for r in rows),
        "judge_refusals": sum(r["judge_refused"] for r in rows),
    }
    path = _write(
        "answers",
        {"env": {**_environment(), "judge_model": judge_model, "seed": seed}, "summary": summary, "rows": rows},
    )
    print(json.dumps(summary, indent=2))
    print(f"-> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rag-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--limit", type=int)
    p_ing.add_argument("--batch", type=int, default=200)
    p_ret = sub.add_parser("retrieval")
    p_ret.add_argument("--limit", type=int)
    p_tune = sub.add_parser("tune-rrf")
    p_tune.add_argument("--limit", type=int)
    p_ans = sub.add_parser("answers")
    p_ans.add_argument("--n", type=int, default=50)
    p_ans.add_argument("--seed", type=int, default=0)
    p_ans.add_argument("--judge-model", default="claude-sonnet-5-5")
    p_ans.add_argument("--yes", action="store_true", help="confirm that this run calls the paid Claude API")
    args = parser.parse_args()

    if args.cmd == "ingest":
        asyncio.run(cmd_ingest(args.limit, args.batch))
    elif args.cmd == "retrieval":
        asyncio.run(cmd_retrieval(args.limit))
    elif args.cmd == "tune-rrf":
        asyncio.run(cmd_tune_rrf(args.limit))
    else:
        if not args.yes:
            parser.exit(
                2,
                f"answers calls the Claude API for {args.n} questions (answer + judge).\n"
                "Re-run with --yes to proceed.\n",
            )
        asyncio.run(cmd_answers(args.n, args.seed, args.judge_model))
