# Verified facts

Only numbers produced by a command in this repo go here, with the date, machine and the result file they came from. Nothing below is an estimate.

## Measured

_None yet._ The evaluation has not been run against a real database (see "Pending runs").

## Pending runs

| Metric | Command | Cost |
|---|---|---|
| Ingest time, documents, chunks | `uv run rag-eval ingest` | free |
| recall@5, recall@10, MRR@10 per mode (lexical / vector / hybrid) | `uv run rag-eval retrieval` | free |
| Search latency p50 / p95 per mode | `uv run rag-eval retrieval` | free |
| Faithfulness, citation precision, cost per question, `/ask` latency p50 / p95 | `uv run rag-eval answers --n 50 --yes` | paid: 50 Haiku answers + 50 Sonnet judge calls |

## Facts about the setup (not performance claims)

- Corpus: BEIR SciFact test split, 300 claims, 5,183 abstracts.
- Embedding model: `BAAI/bge-small-en-v1.5` (384 dimensions), run locally.
- Answer model: `claude-haiku-5-5` at effort `low`; judge: `claude-sonnet-5-5` at effort `medium`.
- Test suite: 25 unit tests passing locally; 6 integration tests run in CI against `pgvector/pgvector:0.8.0-pg17`.
