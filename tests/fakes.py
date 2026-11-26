import hashlib
import math
import re
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from rag_evals.generation import Answer, Citation, Usage
from rag_evals.retrieval import Hit

DIM = 384
_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic bag-of-words embedder: shared words -> higher cosine similarity."""

    dim = DIM

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for w in _WORD.findall(text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class EchoGenerator:
    """Cites the first hit verbatim; lets tests check the API contract without a network call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Hit]]] = []

    async def answer(self, question: str, hits: Sequence[Hit]) -> Answer:
        self.calls.append((question, list(hits)))
        cits = [Citation(source=hits[0].source, cited_text=hits[0].text[:40])] if hits else []
        return Answer(
            text=f"answer to: {question}",
            citations=cits,
            model="claude-haiku-5-5",
            stop_reason="end_turn",
            usage=Usage(input_tokens=1000, output_tokens=100),
        )


def fake_message(blocks: list[dict[str, Any]], stop_reason: str = "end_turn") -> SimpleNamespace:
    content = []
    for b in blocks:
        cits = [SimpleNamespace(**c) for c in b.get("citations", [])] or None
        content.append(SimpleNamespace(type=b["type"], text=b.get("text", ""), citations=cits))
    usage = SimpleNamespace(input_tokens=1200, output_tokens=150, cache_read_input_tokens=None)
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)
