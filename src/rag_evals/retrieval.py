from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_evals.embeddings import Embedder


class Mode(StrEnum):
    LEXICAL = "lexical"
    VECTOR = "vector"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_external_id: str
    title: str
    text: str
    score: float

    @property
    def source(self) -> str:
        return f"chunk:{self.chunk_id}"


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score(d) = sum(1 / (k + rank)), rank starting at 1.

    Ties are broken by first appearance so the output is deterministic.
    """
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    order = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


# OR-semantics full-text query: plainto_tsquery ANDs terms, which returns almost
# nothing for long natural-language questions, so swap '&' for '|'.
_LEXICAL_SQL = text(
    """
    WITH q AS (
        SELECT NULLIF(replace(plainto_tsquery('english', :query)::text, '&', '|'), '')::tsquery AS tsq
    )
    SELECT c.id, ts_rank_cd(c.tsv, q.tsq) AS score
    FROM chunks c, q
    WHERE q.tsq IS NOT NULL AND c.tsv @@ q.tsq
    ORDER BY score DESC, c.id
    LIMIT :limit
    """
)

_VECTOR_SQL = text(
    """
    SELECT c.id, 1 - (c.embedding <=> CAST(:embedding AS vector)) AS score
    FROM chunks c
    ORDER BY c.embedding <=> CAST(:embedding AS vector), c.id
    LIMIT :limit
    """
)

_HYDRATE_SQL = text(
    """
    SELECT c.id, d.external_id, d.title, c.text
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE c.id = ANY(:ids)
    """
)


class HybridRetriever:
    def __init__(self, embedder: Embedder, candidates: int = 50, rrf_k: int = 60) -> None:
        self._embedder = embedder
        self._candidates = candidates
        self._rrf_k = rrf_k

    async def lexical(self, session: AsyncSession, query: str, limit: int) -> list[tuple[int, float]]:
        rows = await session.execute(_LEXICAL_SQL, {"query": query, "limit": limit})
        return [(r[0], float(r[1])) for r in rows]

    async def vector(self, session: AsyncSession, query: str, limit: int) -> list[tuple[int, float]]:
        emb = self._embedder.embed_query(query)
        rows = await session.execute(_VECTOR_SQL, {"embedding": str(emb), "limit": limit})
        return [(r[0], float(r[1])) for r in rows]

    async def search(self, session: AsyncSession, query: str, top_k: int, mode: Mode = Mode.HYBRID) -> list[Hit]:
        if mode is Mode.LEXICAL:
            ranked = (await self.lexical(session, query, top_k))[:top_k]
        elif mode is Mode.VECTOR:
            ranked = (await self.vector(session, query, top_k))[:top_k]
        else:
            lex = await self.lexical(session, query, self._candidates)
            vec = await self.vector(session, query, self._candidates)
            fused = reciprocal_rank_fusion([[i for i, _ in lex], [i for i, _ in vec]], self._rrf_k)
            ranked = fused[:top_k]
        return await self._hydrate(session, ranked)

    async def _hydrate(self, session: AsyncSession, ranked: list[tuple[int, float]]) -> list[Hit]:
        if not ranked:
            return []
        rows = await session.execute(_HYDRATE_SQL, {"ids": [i for i, _ in ranked]})
        by_id = {r[0]: r for r in rows}
        return [
            Hit(
                chunk_id=i,
                document_external_id=by_id[i][1],
                title=by_id[i][2],
                text=by_id[i][3],
                score=s,
            )
            for i, s in ranked
            if i in by_id
        ]
