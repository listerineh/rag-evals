# Verified facts

Only numbers produced by a command in this repo go here, with the date, machine and the result file they came from. Nothing below is an estimate.

## Measured

- 2026-11-26, GitHub Actions `ubuntu-latest`, `pgvector/pgvector:0.8.0-pg17`, commit `ec4537f`: ruff, mypy (strict) and all 31 tests passed, including the 6 integration tests against real Postgres + pgvector (Alembic migration, hybrid search in all three modes, `/ask` end to end with a fake model).
### Ingest — 2026-11-26, Mac (Darwin arm64), Python 3.12.11, Postgres 17 + pgvector 0.8.0 in Docker

`uv run rag-eval ingest` → `eval/results/20261126T212259Z-ingest.json`

| Fact | Value |
|---|---|
| Documents | 5,183 |
| Chunks (220 words, 40 overlap) | 7,145 |
| Time, including local embeddings on CPU | 238.6 s |

### Retrieval — same machine, 300 SciFact test claims, document-level metrics

`uv run rag-eval retrieval` → `eval/results/20261126T212330Z-retrieval.json`

| Mode | recall@5 | recall@10 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| lexical (`ts_rank_cd`, OR query) | 0.426 | 0.521 | 0.300 | 36.6 | 100.6 |
| vector (bge-small, HNSW) | **0.754** | **0.829** | **0.668** | **6.0** | **11.0** |
| hybrid (RRF, k = 60, equal weights) | 0.658 | 0.756 | 0.551 | 39.7 | 112.8 |

Finding: on SciFact, equal-weight hybrid search is worse than vector search alone (recall@10 0.756 vs 0.829) and 6.6× slower at p50. The lexical side is weak (recall@10 0.521) and RRF gives it the same vote as the vector side. Latency includes embedding the query; the lexical query scans every chunk that shares any term.

### RRF lexical weight, tuned on the train split — same machine, 809 SciFact train claims (disjoint from test)

`uv run rag-eval tune-rrf` → `eval/results/20261126T212846Z-tune-rrf.json`. Vector weight fixed at 1, k = 60, 50 candidates per side.

| Lexical weight | recall@10 | MRR@10 |
|---|---|---|
| **0.0** | **0.861** | **0.700** |
| 0.05 | 0.860 | 0.697 |
| 0.1 | 0.854 | 0.682 |
| 0.2 | 0.850 | 0.660 |
| 0.3 | 0.842 | 0.643 |
| 0.5 | 0.829 | 0.625 |
| 0.75 | 0.826 | 0.607 |
| 1.0 | 0.798 | 0.583 |

(0.15, 0.25 and 0.4 are in the result file and fall between their neighbours.)

Every non-zero weight lowers both metrics, monotonically. The best weight is 0, which is vector search alone, so the test-split number for it is the `vector` row above (recall@10 0.829). Consequence in code: `DEFAULT_MODE = Mode.VECTOR`; hybrid remains available with `mode=hybrid`.

### Answers and judge — 2026-11-27, same machine, 50 SciFact test claims (seed 0)

`uv run rag-eval answers --n 50 --yes` → `eval/results/20261127T174254Z-answers.json`. Answers: `claude-haiku-5-5` at effort `low`, top 6 chunks from vector search. Judge: `claude-sonnet-5-5`. Run by the user from their own terminal; ingest re-run the same day (5,183 docs, 7,145 chunks, 236.6 s, `20261127T173634Z-ingest.json`).

| Fact | Value |
|---|---|
| Faithfulness (share of an answer's claims the judge found supported by the retrieved chunks), mean | 0.946 |
| Citation precision (share of cited documents that SciFact labels relevant), mean | 0.643 |
| Answers with at least one citation | 43 / 50 |
| Answer refusals / judge refusals | 1 / 0 |
| `/ask` latency, retrieval + answer, p50 / p95 | 3,291 ms / 4,735 ms |
| Answer cost per question | $0.00071 |
| Judge cost per question | $0.0092 |
| Total cost of the run | $0.50 ($0.035 answers + $0.46 judge) |

Findings: the answers rarely say something the retrieved chunks do not support (faithfulness 0.946; 13 of 50 below 1.0, the lowest 0.5). Citations are the weaker side: on average about a third of an answer's cited documents are not among SciFact's relevant ones. Not measured here is why; one candidate is retrieval missing the relevant abstract for some claims (recall@10 0.829), another is that SciFact labels few documents per claim. Judging costs 13× more than answering.

## Facts about the setup (not performance claims)

- Corpus: BEIR SciFact test split, 300 claims, 5,183 abstracts.
- Embedding model: `BAAI/bge-small-en-v1.5` (384 dimensions), run locally.
- Answer model: `claude-haiku-5-5` at effort `low`; judge: `claude-sonnet-5-5` at effort `medium`.
