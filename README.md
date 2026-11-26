# rag-evals

[English](#english) · [Español](#español)

## English

A retrieval-augmented generation (RAG) service with an evaluation harness that reports **measured** numbers instead of vibes: retrieval recall, answer faithfulness, citation precision, latency and cost per question.

The harness changed the design. Hybrid search (full-text + vectors) was the plan; on SciFact it measured *worse* than vector search alone, and tuning the full-text weight on the train split drove it to zero. Vector search is now the default and hybrid is an option. Numbers: [`docs/verified-facts.md`](docs/verified-facts.md).

| SciFact test, 300 claims | recall@10 | MRR@10 | p50 |
|---|---|---|---|
| vector (default) | **0.829** | **0.668** | **6.0 ms** |
| hybrid, equal-weight RRF | 0.756 | 0.551 | 39.7 ms |
| full-text only | 0.521 | 0.300 | 36.6 ms |

- **API**: FastAPI (`/ingest`, `/search`, `/ask`, `/health`), async SQLAlchemy 2.x, Pydantic v2.
- **Storage**: Postgres 17 + pgvector. Schema managed with Alembic.
- **Search modes**: `vector` (default: cosine over a pgvector HNSW index), `lexical` (Postgres `tsvector` + `ts_rank_cd`, OR semantics) and `hybrid` (both, fused with weighted Reciprocal Rank Fusion, k = 60). Weights are tuned on SciFact's train split, never on the test split the metrics come from.
- **Embeddings**: `BAAI/bge-small-en-v1.5` run locally with fastembed (ONNX). No embedding API cost, same vectors in CI and in production.
- **Answers with citations**: retrieved chunks go to Claude (`claude-haiku-5-5`) as native `search_result` blocks with citations enabled, so every citation points back to a chunk id the API returned, not to text the model made up.
- **Evaluation**: BEIR SciFact (5,183 abstracts, 300 test claims with expert relevance labels) and an LLM judge (`claude-sonnet-5-5`, structured output) that scores faithfulness claim by claim.

### How it works

```
client ──► FastAPI /ask
             ├─► pgvector HNSW ─────────────────────┐   (default)
             ├─► Postgres full-text ─► RRF ◄────────┤   (mode=hybrid)
             │                                       ▼
             └─► Claude + search_result blocks ◄── top 6 chunks ─► answer + citations + cost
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
- **Vector by default, because the measurement said so.** Equal-weight RRF lost to vector search alone on the test split (recall@10 0.756 vs 0.829). Sweeping the full-text weight on the 809 train claims, every non-zero weight lowered recall, so the best weight was 0. Hybrid stays available for corpora where exact terms matter (product codes, IDs), which SciFact does not test. Trade-off: a query that only matches on a rare exact term can be missed.
- **Local embeddings.** Zero cost per query and deterministic CI, at the price of a smaller model than hosted embedding APIs.
- **Native citation blocks.** The model cites `search_result` sources by id, so citation precision can be computed against the relevance labels directly.

### License

MIT

---

## Español

Un servicio RAG (generación aumentada con recuperación) con un arnés de evaluación que reporta números **medidos**: recall de la recuperación, fidelidad de las respuestas, precisión de las citas, latencia y costo por pregunta.

El arnés cambió el diseño: la búsqueda híbrida era el plan, pero en SciFact rindió *peor* que la vectorial sola (recall@10 0,756 vs 0,829), y al ajustar el peso del texto completo con el split de train el mejor valor fue 0. Ahora la vectorial es el modo por defecto y la híbrida es opcional.

- **API**: FastAPI (`/ingest`, `/search`, `/ask`, `/health`), SQLAlchemy 2.x asíncrono, Pydantic v2.
- **Almacenamiento**: Postgres 17 + pgvector, esquema con migraciones Alembic.
- **Modos de búsqueda**: `vector` (por defecto, coseno sobre un índice HNSW de pgvector), `lexical` (`tsvector` + `ts_rank_cd` de Postgres) e `hybrid` (ambos, fusionados con Reciprocal Rank Fusion ponderado, k = 60). Los pesos se ajustan con el split de train de SciFact, nunca con el de test.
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
- **Vectorial por defecto, porque la medición lo dijo**: RRF con pesos iguales perdía contra la búsqueda vectorial sola en test (recall@10 0,756 vs 0,829). Al barrer el peso del texto completo en las 809 claims de train, cualquier peso mayor a 0 bajaba el recall. La híbrida sigue disponible para corpus donde importan términos exactos (códigos, IDs). Trade-off: una consulta que solo coincide en un término raro y exacto puede perderse.
- **Embeddings locales**: costo cero por consulta y CI determinista, a cambio de un modelo más pequeño que las APIs hospedadas.
- **Bloques de cita nativos**: el modelo cita las fuentes por id, así que la precisión de citas se calcula directo contra las etiquetas de relevancia.

### Licencia

MIT
