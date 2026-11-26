from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_evals.eval import metrics, scifact
from rag_evals.eval.judge import parse_verdict


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "recall", "mrr"),
    [
        (["a", "b", "c"], {"a"}, 1, 1.0, 1.0),
        (["x", "a", "b"], {"a", "b"}, 2, 0.5, 0.5),
        (["x", "y", "z"], {"a"}, 3, 0.0, 0.0),
        (["x", "y", "a"], {"a"}, 2, 0.0, 0.0),
        (["x", "y", "a"], {"a"}, 3, 1.0, 1 / 3),
    ],
)
def test_recall_and_mrr(ranked: list[str], relevant: set[str], k: int, recall: float, mrr: float) -> None:
    assert metrics.recall_at_k(ranked, relevant, k) == pytest.approx(recall)
    assert metrics.mrr_at_k(ranked, relevant, k) == pytest.approx(mrr)


def test_dedupe_keeps_first_rank() -> None:
    assert metrics.dedupe_in_order(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


def test_citation_precision() -> None:
    assert metrics.citation_precision([], {"a"}) is None
    assert metrics.citation_precision(["a", "a", "b"], {"a"}) == pytest.approx(0.5)


def test_percentile() -> None:
    assert metrics.percentile([5.0], 95) == 5.0
    assert metrics.percentile([float(i) for i in range(1, 101)], 50) == pytest.approx(50.5)


def _judge_msg(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        model="claude-sonnet-5-5",
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=2000, output_tokens=300),
        content=[SimpleNamespace(type="text", text=text)],
    )


def test_parse_verdict_counts_supported_claims() -> None:
    v = parse_verdict(
        _judge_msg('{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'),
        "claude-sonnet-5-5",
    )
    assert (v.supported, v.total, v.faithfulness) == (1, 2, 0.5)
    assert v.cost_usd == pytest.approx((2000 * 2 + 300 * 10) / 1_000_000)


def test_parse_verdict_refusal_is_unscored() -> None:
    v = parse_verdict(_judge_msg("", stop="refusal"), "claude-sonnet-5-5")
    assert v.refused and v.faithfulness is None


def test_scifact_loader_keeps_only_positive_test_qrels(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "1", "title": "T1", "text": "one"}\n{"_id": "2", "title": "T2", "text": "two"}\n'
    )
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "claim one"}\n{"_id": "q9", "text": "train"}\n')
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\t1\t1\nq1\t2\t0\n")
    corpus = scifact.load(tmp_path)
    assert corpus.qrels == {"q1": {"1"}}
    assert corpus.queries == {"q1": "claim one"}
    assert corpus.docs["2"] == ("T2", "two")


def test_hugging_face_parquet_converts_to_beir_jsonl(tmp_path: Path) -> None:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(pa.table({"_id": ["4983", "5836"], "title": ["T", None], "text": ["a", "b"]}), buf)
    n = scifact._parquet_to_jsonl(buf.getvalue(), tmp_path / "corpus.jsonl")
    rows = [line for line in (tmp_path / "corpus.jsonl").read_text().splitlines()]
    assert n == 2
    assert rows[1] == '{"_id": "5836", "title": "", "text": "b"}'
