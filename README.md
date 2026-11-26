# rag-evals

[English](#english) · [Español](#español)

## English

A retrieval-augmented generation (RAG) service with an evaluation harness that reports **measured** numbers instead of vibes: retrieval recall, answer faithfulness, citation precision, latency and cost per question.

- **API**: FastAPI (`/ingest`, `/search`, `/ask`, `/health`), async SQLAlchemy 2.x, Pydantic v2.
- **Storage**: Postgres 17 + pgvector. Schema managed with Alembic.
- **Hybrid search**: Postgres full-text ranking (`tsvector` + `ts_rank_cd`, OR semantics) and cosine vector search (HNSW), fused with weighted Reciprocal Rank Fusion (k = 60). The weight of the full-text vote is tuned on SciFact's train split, never on the test split the metrics come from.
- **Embeddings**: `BAAI/bge-small-en-v1.5` run locally with fastembed (ONNX). No embedding API cost, same vectors in CI and in production.
- **Answers with citations**: retrieved chunks go to Claude (`claude-haiku-5-5`) as native `search_result` blocks with citations enabled, so every citation points back to a chunk id the API returned, not to text the model made up.
- **Evaluation**: BEIR SciFact (5,183 abstracts, 300 test claims with expert relevance labels) and an LLM judge (`claude-sonnet-5-5`, structured output) that scores faithfulness claim by claim.

### How it works

```
client ──► FastAPI /ask
             ├─► Postgres full-text (top 50) ─┐
             ├─► pgvector HNSW (top 50) ──────┼─► RRF ─► top 6 chunks
             │                                 │
             └─► Claude + search_result blocks ◄┘ ─► answer + citations + cost
```

### Run it

```bash
docker compose up -d db
uv sync
uv run alembic upgrade head
export ANTHROPIC_API_KEY=...        # only needed for /ask and `rag-eval answers`
uv run rag-evals                     # API on :8000
```

```bash
curl -s localhost:8000/ingest -H 'content-type: application/json' \
  -d '{"documents":[{"external_id":"pg","title":"Postgres","text":"PostgreSQL ships full-text search."}]}'
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Does Postgres have full-text search?"}'
```

### Evaluate

```bash
uv run rag-eval ingest                # download SciFact and index it (free, local embeddings)
uv run rag-eval retrieval             # recall@5/10, MRR@10, p50/p95 latency for lexical, vector, hybrid (free)
uv run rag-eval tune-rrf              # sweep the RRF lexical weight on the train split (free)
uv run rag-eval answers --n 50 --yes  # answers + judge on a fixed sample (paid API calls)
```

Each run writes a JSON file to `eval/results/` with the environment (machine, models, chunking) and per-question rows. Numbers that end up in [`docs/verified-facts.md`](docs/verified-facts.md) come only from those files.

### Tests

```bash
uv run pytest                         # unit tests; integration tests skip without a database
docker compose up -d db && docker compose exec db createdb -U rag rag_test
RAG_TEST_DATABASE_URL=postgresql+asyncpg://rag:rag@localhost:5432/rag_test uv run pytest
```

CI runs ruff, mypy (strict) and the full suite against a pgvector service container.

### Design decisions

- **Postgres full-text instead of a BM25 extension.** `ts_rank_cd` is not BM25 (no IDF saturation), but it ships with Postgres and needs no extra extension. The ablation in `rag-eval retrieval` shows what the lexical side contributes.
- **Weighted RRF, tuned on train.** Full-text and cosine scores live on different scales, so ranks are fused instead of scores. The first measurement showed equal-weight RRF *losing* to vector search alone (recall@10 0.756 vs 0.829) because the full-text side is weak, so the full-text vote gets a weight picked on the 809 train claims and is then checked on the 300 test claims.
- **Local embeddings.** Zero cost per query and deterministic CI, at the price of a smaller model than hosted embedding APIs.
- **Native citation blocks.** The model cites `search_result` sources by id, so citation precision can be computed against the relevance labels directly.

### License

MIT

---

## Español

Un servicio RAG (generación aumentada con recuperación) con un arnés de evaluación que reporta números **medidos**: recall de la recuperación, fidelidad de las respuestas, precisión de las citas, latencia y costo por pregunta.

- **API**: FastAPI (`/ingest`, `/search`, `/ask`, `/health`), SQLAlchemy 2.x asíncrono, Pydantic v2.
- **Almacenamiento**: Postgres 17 + pgvector, esquema con migraciones Alembic.
- **Búsqueda híbrida**: ranking de texto completo de Postgres (`tsvector` + `ts_rank_cd`, semántica OR) y búsqueda vectorial por coseno (HNSW), fusionadas con Reciprocal Rank Fusion (k = 60).
- **Embeddings**: `BAAI/bge-small-en-v1.5` en local con fastembed (ONNX). Sin costo de API de embeddings y con los mismos vectores en CI y en producción.
- **Respuestas con citas**: los fragmentos recuperados van a Claude (`claude-haiku-5-5`) como bloques nativos `search_result` con citas activadas; cada cita apunta a un id de fragmento que devolvió la API.
- **Evaluación**: BEIR SciFact (5.183 resúmenes, 300 afirmaciones de prueba con etiquetas de relevancia de expertos) y un juez LLM (`claude-sonnet-5-5`, salida estructurada) que evalúa la fidelidad afirmación por afirmación.

### Cómo correrlo

```bash
docker compose up -d db
uv sync
uv run alembic upgrade head
export ANTHROPIC_API_KEY=...        # solo para /ask y `rag-eval answers`
uv run rag-evals                     # API en :8000
```

### Evaluar

```bash
uv run rag-eval ingest                # descarga SciFact y lo indexa (gratis)
uv run rag-eval retrieval             # recall@5/10, MRR@10 y latencia p50/p95 por modo (gratis)
uv run rag-eval answers --n 50 --yes  # respuestas + juez sobre una muestra fija (llamadas pagadas)
```

Cada corrida escribe un JSON en `eval/results/` con el entorno (máquina, modelos, chunking) y el detalle por pregunta. Solo esos archivos alimentan [`docs/verified-facts.md`](docs/verified-facts.md).

### Decisiones de diseño

- **Texto completo de Postgres en vez de una extensión BM25**: `ts_rank_cd` no es BM25, pero viene con Postgres y no requiere extensiones extra. La ablación de `rag-eval retrieval` mide cuánto aporta.
- **RRF ponderado, ajustado en train**: las escalas de texto completo y coseno no son comparables, así que se fusionan rangos. La primera medición mostró que RRF con pesos iguales *perdía* contra la búsqueda vectorial sola (recall@10 0,756 vs 0,829), así que el voto de texto completo lleva un peso elegido con las 809 claims de train y se verifica en las 300 de test.
- **Embeddings locales**: costo cero por consulta y CI determinista, a cambio de un modelo más pequeño que las APIs hospedadas.
- **Bloques de cita nativos**: el modelo cita las fuentes por id, así que la precisión de citas se calcula directo contra las etiquetas de relevancia.

### Licencia

MIT
