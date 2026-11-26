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

### Not measured yet

| Metric | Command | Cost |
|---|---|---|
| RRF lexical weight picked on the train split (809 claims) | `uv run rag-eval tune-rrf` | free |
| Test-split retrieval with that weight | `RAG_RRF_LEXICAL_WEIGHT=<w> uv run rag-eval retrieval` | free |
| Faithfulness, citation precision, cost per question, `/ask` latency p50 / p95 | `uv run rag-eval answers --n 50 --yes` | paid: 50 Haiku answers + 50 Sonnet judge calls |

## Facts about the setup (not performance claims)

- Corpus: BEIR SciFact test split, 300 claims, 5,183 abstracts.
- Embedding model: `BAAI/bge-small-en-v1.5` (384 dimensions), run locally.
- Answer model: `claude-haiku-5-5` at effort `low`; judge: `claude-sonnet-5-5` at effort `medium`.
