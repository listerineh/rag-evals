"""Runs against a real Postgres + pgvector. Set RAG_TEST_DATABASE_URL to enable.

The database is dropped and re-migrated with Alembic at the start of the module.
"""

import os
from collections.abc import AsyncIterator

import pytest
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from alembic import command
from rag_evals.api import create_app
from rag_evals.db import make_engine, make_sessionmaker
from rag_evals.retrieval import HybridRetriever, Mode
from rag_evals.schemas import DocumentIn
from rag_evals.service import RagService
from tests.fakes import EchoGenerator, HashingEmbedder

DB_URL = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DB_URL, reason="RAG_TEST_DATABASE_URL not set"),
]

DOCS = [
    DocumentIn(
        external_id="pg",
        title="Postgres",
        text="PostgreSQL supports full text search with tsvector and GIN indexes.",
    ),
    DocumentIn(
        external_id="vec",
        title="pgvector",
        text="pgvector adds HNSW indexes for approximate nearest neighbour search.",
    ),
    DocumentIn(
        external_id="cats",
        title="Cats",
        text="Domestic cats sleep for most of the day and hunt at dawn.",
    ),
]


@pytest.fixture(scope="module")
async def engine() -> AsyncIterator[AsyncEngine]:
    assert DB_URL
    eng = make_engine(DB_URL)
    async with eng.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS chunks, documents, alembic_version CASCADE"))
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", DB_URL)
    async with eng.begin() as conn:
        await conn.run_sync(lambda sync_conn: _upgrade(cfg, sync_conn))
    yield eng
    await eng.dispose()


def _upgrade(cfg: Config, connection: object) -> None:
    cfg.attributes["connection"] = connection
    command.upgrade(cfg, "head")


@pytest.fixture(scope="module")
def sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return make_sessionmaker(engine)


@pytest.fixture(scope="module")
def generator() -> EchoGenerator:
    return EchoGenerator()


@pytest.fixture(scope="module")
def service(generator: EchoGenerator) -> RagService:
    embedder = HashingEmbedder()
    return RagService(
        embedder=embedder,
        retriever=HybridRetriever(embedder, candidates=10, rrf_k=60),
        generator=generator,
        chunk_tokens=6,
        chunk_overlap=2,
        top_k=3,
    )


@pytest.fixture(scope="module")
async def ingested(service: RagService, sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    async with sessionmaker() as s:
        _, chunks = await service.ingest(s, DOCS)
    return chunks


async def test_ingest_chunks_and_reingest_replaces(
    service: RagService, sessionmaker: async_sessionmaker[AsyncSession], ingested: int
) -> None:
    assert ingested > len(DOCS)  # small windows force several chunks per doc
    async with sessionmaker() as s:
        await service.ingest(s, [DOCS[0]])
        n = await s.scalar(
            text("SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.external_id = 'pg'")
        )
        total = await s.scalar(text("SELECT count(*) FROM chunks"))
    assert n is not None and n > 0
    assert total == ingested


@pytest.mark.parametrize("mode", list(Mode))
async def test_search_modes_find_the_relevant_document(
    service: RagService,
    sessionmaker: async_sessionmaker[AsyncSession],
    ingested: int,
    mode: Mode,
) -> None:
    async with sessionmaker() as s:
        hits = await service.search(s, "full text search tsvector", 3, mode)
    assert hits, mode
    assert hits[0].document_external_id == "pg"


async def test_lexical_returns_nothing_for_unknown_terms(
    service: RagService, sessionmaker: async_sessionmaker[AsyncSession], ingested: int
) -> None:
    async with sessionmaker() as s:
        assert await service.search(s, "zzzqqq", 3, Mode.LEXICAL) == []


async def test_ask_endpoint_returns_answer_with_citations(
    service: RagService,
    sessionmaker: async_sessionmaker[AsyncSession],
    ingested: int,
    generator: EchoGenerator,
) -> None:
    app = create_app(service=service, sessionmaker=sessionmaker)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        health = await client.get("/health")
        resp = await client.post("/ask", json={"question": "how does pgvector index vectors?"})
    assert health.json() == {"status": "ok"}
    assert resp.status_code == 200
    body = resp.json()
    assert body["sources"][0]["document_id"] == "vec"
    assert body["citations"][0]["document_id"] == "vec"
    assert body["usage"]["cost_usd"] > 0
    assert generator.calls[-1][0] == "how does pgvector index vectors?"
