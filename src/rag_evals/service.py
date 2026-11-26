import time
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_evals.chunking import chunk_text
from rag_evals.embeddings import Embedder
from rag_evals.generation import Answer, Generator
from rag_evals.models import Chunk, Document
from rag_evals.retrieval import DEFAULT_MODE, Hit, HybridRetriever, Mode
from rag_evals.schemas import DocumentIn


@dataclass(frozen=True)
class AskResult:
    answer: Answer
    hits: list[Hit]
    retrieval_ms: float
    generation_ms: float


class RagService:
    def __init__(
        self,
        embedder: Embedder,
        retriever: HybridRetriever,
        generator: Generator,
        chunk_tokens: int,
        chunk_overlap: int,
        top_k: int,
    ) -> None:
        self._embedder = embedder
        self._retriever = retriever
        self._generator = generator
        self._chunk_tokens = chunk_tokens
        self._chunk_overlap = chunk_overlap
        self._top_k = top_k

    async def ingest(self, session: AsyncSession, docs: Sequence[DocumentIn]) -> tuple[int, int]:
        """Upsert by external_id: re-ingesting a document replaces its chunks."""
        total_chunks = 0
        for doc in docs:
            pieces = chunk_text(doc.text, self._chunk_tokens, self._chunk_overlap)
            vectors = self._embedder.embed_documents(pieces)
            existing = await session.scalar(select(Document).where(Document.external_id == doc.external_id))
            if existing is None:
                existing = Document(external_id=doc.external_id, title=doc.title)
                session.add(existing)
                await session.flush()
            else:
                existing.title = doc.title
                await session.execute(delete(Chunk).where(Chunk.document_id == existing.id))
            session.add_all(
                Chunk(document_id=existing.id, ord=i, text=t, embedding=v)
                for i, (t, v) in enumerate(zip(pieces, vectors, strict=True))
            )
            total_chunks += len(pieces)
        await session.commit()
        return len(docs), total_chunks

    @property
    def retriever(self) -> HybridRetriever:
        return self._retriever

    async def search(self, session: AsyncSession, query: str, top_k: int, mode: Mode) -> list[Hit]:
        return await self._retriever.search(session, query, top_k, mode)

    async def ask(
        self,
        session: AsyncSession,
        question: str,
        top_k: int | None = None,
        mode: Mode = DEFAULT_MODE,
    ) -> AskResult:
        t0 = time.perf_counter()
        hits = await self._retriever.search(session, question, top_k or self._top_k, mode)
        t1 = time.perf_counter()
        answer = await self._generator.answer(question, hits)
        t2 = time.perf_counter()
        return AskResult(
            answer=answer,
            hits=hits,
            retrieval_ms=(t1 - t0) * 1000,
            generation_ms=(t2 - t1) * 1000,
        )
