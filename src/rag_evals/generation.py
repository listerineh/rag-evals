from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import anthropic
from anthropic.types import MessageParam, SearchResultBlockParam, TextBlockParam

from rag_evals.pricing import cost_usd
from rag_evals.retrieval import Hit

Effort = Literal["low", "medium", "high", "xhigh", "max"]

SYSTEM_PROMPT = (
    "You answer questions using only the search results provided in the user turn. "
    "Cite the results that support each claim. If the results do not contain the answer, "
    "say that the provided sources do not answer the question instead of guessing. "
    "Keep answers short: two to five sentences."
)


@dataclass(frozen=True)
class Citation:
    source: str
    cited_text: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0

    def cost(self, model: str) -> float:
        return cost_usd(model, self.input_tokens, self.output_tokens, self.cache_read_tokens)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    model: str
    stop_reason: str | None
    usage: Usage
    refused: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        return self.usage.cost(self.model)


class Generator(Protocol):
    async def answer(self, question: str, hits: Sequence[Hit]) -> Answer: ...


def build_messages(question: str, hits: Sequence[Hit]) -> list[MessageParam]:
    results: list[SearchResultBlockParam | TextBlockParam] = [
        {
            "type": "search_result",
            "source": hit.source,
            "title": hit.title or hit.document_external_id,
            "content": [{"type": "text", "text": hit.text}],
            "citations": {"enabled": True},
        }
        for hit in hits
    ]
    results.append({"type": "text", "text": question})
    return [{"role": "user", "content": results}]


def parse_response(message: Any, model: str) -> Answer:
    parts: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for block in message.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for cit in block.citations or []:
            if getattr(cit, "type", None) != "search_result_location":
                continue
            key = (cit.source, cit.cited_text)
            if key not in seen:
                seen.add(key)
                citations.append(Citation(source=cit.source, cited_text=cit.cited_text))
    usage = Usage(
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        cache_read_tokens=message.usage.cache_read_input_tokens or 0,
    )
    return Answer(
        text="".join(parts).strip(),
        citations=citations,
        model=model,
        stop_reason=message.stop_reason,
        usage=usage,
        refused=message.stop_reason == "refusal",
    )


class ClaudeGenerator:
    def __init__(
        self,
        model: str,
        effort: Effort = "low",
        max_tokens: int = 4096,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self._client = client or anthropic.AsyncAnthropic()
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    async def answer(self, question: str, hits: Sequence[Hit]) -> Answer:
        message = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            output_config={"effort": self._effort},
            messages=build_messages(question, hits),
        )
        return parse_response(message, self._model)
