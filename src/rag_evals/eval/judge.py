"""LLM-as-judge for faithfulness: split the answer into claims and check each one
against the sources the answer was given (not against world knowledge)."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import anthropic

from rag_evals.pricing import cost_usd
from rag_evals.retrieval import Hit

JUDGE_SYSTEM = (
    "You grade whether an answer is grounded in the provided sources. "
    "Split the answer into atomic factual claims. For each claim decide whether the sources "
    "explicitly support it. Statements that the sources do not answer the question count as "
    "supported when the sources indeed lack the answer. Use only the sources, not outside knowledge."
)

JUDGE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Verdict:
    supported: int
    total: int
    cost_usd: float
    model: str
    refused: bool = False

    @property
    def faithfulness(self) -> float | None:
        return None if self.refused or self.total == 0 else self.supported / self.total


def render_prompt(question: str, answer: str, hits: Sequence[Hit]) -> str:
    sources = "\n\n".join(f"[{h.source}] {h.text}" for h in hits)
    return f"<sources>\n{sources}\n</sources>\n\n<question>{question}</question>\n\n<answer>{answer}</answer>"


def parse_verdict(message: Any, requested_model: str) -> Verdict:
    model = getattr(message, "model", None) or requested_model
    usage = message.usage
    cost = cost_usd(model, usage.input_tokens, usage.output_tokens) if model in _PRICED else 0.0
    if message.stop_reason == "refusal":
        return Verdict(supported=0, total=0, cost_usd=cost, model=model, refused=True)
    raw = next(b.text for b in message.content if b.type == "text")
    claims = json.loads(raw)["claims"]
    return Verdict(
        supported=sum(1 for c in claims if c["supported"]),
        total=len(claims),
        cost_usd=cost,
        model=model,
    )


_PRICED = {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"}


class ClaudeJudge:
    def __init__(self, model: str = "claude-sonnet-5-5", client: anthropic.AsyncAnthropic | None = None) -> None:
        self._client = client or anthropic.AsyncAnthropic()
        self._model = model

    async def judge(self, question: str, answer: str, hits: Sequence[Hit]) -> Verdict:
        message = await self._client.beta.messages.create(
            model=self._model,
            max_tokens=8000,
            system=JUDGE_SYSTEM,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            messages=[{"role": "user", "content": render_prompt(question, answer, hits)}],
        )
        return parse_verdict(message, self._model)
