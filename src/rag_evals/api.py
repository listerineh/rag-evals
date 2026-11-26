from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_evals.config import Settings, get_settings
from rag_evals.db import make_engine, make_sessionmaker
from rag_evals.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    IngestRequest,
    IngestResponse,
    SearchHitOut,
    SearchRequest,
    SourceOut,
    UsageOut,
)
from rag_evals.service import RagService


def build_service(settings: Settings) -> RagService:
    from rag_evals.embeddings import FastEmbedder
    from rag_evals.generation import ClaudeGenerator
    from rag_evals.retrieval import HybridRetriever

    embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim)
    return RagService(
        embedder=embedder,
        retriever=HybridRetriever(
            embedder, settings.candidates_per_retriever, settings.rrf_k, settings.rrf_lexical_weight
        ),
        generator=ClaudeGenerator(settings.answer_model, settings.answer_effort, settings.answer_max_tokens),
        chunk_tokens=settings.chunk_tokens,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
    )


def create_app(
    service: RagService | None = None,
    sessionmaker: async_sessionmaker[AsyncSession] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        engine = None
        if sessionmaker is None:
            engine = make_engine(settings.database_url)
            app.state.sessionmaker = make_sessionmaker(engine)
        else:
            app.state.sessionmaker = sessionmaker
        app.state.service = service or build_service(settings)
        yield
        if engine is not None:
            await engine.dispose()

    app = FastAPI(title="rag-evals", version="0.1.0", lifespan=lifespan)

    async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
        async with request.app.state.sessionmaker() as session:
            yield session

    def get_service(request: Request) -> RagService:
        svc: RagService = request.app.state.service
        return svc

    SessionDep = Annotated[AsyncSession, Depends(get_session)]
    ServiceDep = Annotated[RagService, Depends(get_service)]

    @app.get("/health")
    async def health(session: SessionDep) -> dict[str, str]:
        await session.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(body: IngestRequest, session: SessionDep, svc: ServiceDep) -> IngestResponse:
        docs, chunks = await svc.ingest(session, body.documents)
        return IngestResponse(documents=docs, chunks=chunks)

    @app.post("/search", response_model=list[SearchHitOut])
    async def search(body: SearchRequest, session: SessionDep, svc: ServiceDep) -> list[SearchHitOut]:
        hits = await svc.search(session, body.query, body.top_k, body.mode)
        return [
            SearchHitOut(
                source=h.source,
                document_id=h.document_external_id,
                score=h.score,
                text=h.text,
            )
            for h in hits
        ]

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, session: SessionDep, svc: ServiceDep) -> AskResponse:
        result = await svc.ask(session, body.question, body.top_k, body.mode)
        by_source = {h.source: h for h in result.hits}
        a = result.answer
        return AskResponse(
            answer=a.text,
            citations=[
                CitationOut(
                    source=c.source,
                    document_id=by_source[c.source].document_external_id,
                    cited_text=c.cited_text,
                )
                for c in a.citations
                if c.source in by_source
            ],
            sources=[
                SourceOut(
                    source=h.source,
                    document_id=h.document_external_id,
                    title=h.title,
                    text=h.text,
                )
                for h in result.hits
            ],
            model=a.model,
            refused=a.refused,
            usage=UsageOut(
                input_tokens=a.usage.input_tokens,
                output_tokens=a.usage.output_tokens,
                cost_usd=a.cost_usd,
            ),
            retrieval_ms=round(result.retrieval_ms, 2),
            generation_ms=round(result.generation_ms, 2),
        )

    return app
