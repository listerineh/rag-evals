"""Retrieval and answer metrics. Retrieval is scored at document level: chunks are
collapsed to their parent document in rank order before cutting at k."""

from collections.abc import Iterable, Sequence
from statistics import quantiles


def dedupe_in_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(ranked_docs: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("relevant set is empty")
    return len(set(ranked_docs[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked_docs: Sequence[str], relevant: set[str], k: int) -> float:
    for rank, doc in enumerate(ranked_docs[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def citation_precision(cited_docs: Sequence[str], relevant: set[str]) -> float | None:
    """Share of cited documents that are relevant; None when the answer cites nothing."""
    unique = set(cited_docs)
    if not unique:
        return None
    return len(unique & relevant) / len(unique)


def percentile(values: Sequence[float], pct: int) -> float:
    if not values:
        raise ValueError("no values")
    if len(values) == 1:
        return float(values[0])
    return quantiles(values, n=100, method="inclusive")[pct - 1]


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0
