from typing import Any

import pytest

from rag_evals.chunking import chunk_text
from rag_evals.generation import build_messages, parse_response
from rag_evals.pricing import cost_usd
from rag_evals.retrieval import Hit, reciprocal_rank_fusion
from tests.fakes import fake_message


@pytest.mark.parametrize(
    ("words", "size", "overlap", "expected"),
    [
        (0, 5, 1, []),
        (3, 5, 1, ["w0 w1 w2"]),
        (5, 5, 1, ["w0 w1 w2 w3 w4"]),
        (8, 5, 2, ["w0 w1 w2 w3 w4", "w3 w4 w5 w6 w7"]),
        (9, 5, 2, ["w0 w1 w2 w3 w4", "w3 w4 w5 w6 w7", "w6 w7 w8"]),
    ],
)
def test_chunk_text_windows(words: int, size: int, overlap: int, expected: list[str]) -> None:
    text = " ".join(f"w{i}" for i in range(words))
    assert chunk_text(text, size, overlap) == expected


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (5, 5), (5, -1)])
def test_chunk_text_rejects_bad_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", size, overlap)


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == 1  # rank 1 + rank 2
    assert ids[1] == 3  # rank 3 + rank 1
    assert set(ids) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_is_deterministic_on_ties() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([[7], [9]])] == [7, 9]


def test_cost_uses_per_million_rates() -> None:
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_usd("claude-sonnet-5-5", 2000, 500) == pytest.approx(0.009)
    with pytest.raises(KeyError):
        cost_usd("unknown-model", 1, 1)


def test_build_messages_sends_search_results_with_citations() -> None:
    hits = [Hit(chunk_id=5, document_external_id="d1", title="T", text="alpha", score=1.0)]
    [msg] = build_messages("why?", hits)
    content: list[Any] = list(msg["content"])
    assert content[0]["type"] == "search_result"
    assert content[0]["source"] == "chunk:5"
    assert content[0]["citations"] == {"enabled": True}
    assert content[-1] == {"type": "text", "text": "why?"}


def test_parse_response_collects_unique_search_result_citations() -> None:
    cit = {"type": "search_result_location", "source": "chunk:5", "cited_text": "alpha"}
    msg = fake_message(
        [
            {"type": "thinking"},
            {"type": "text", "text": "Alpha is true. ", "citations": [cit]},
            {
                "type": "text",
                "text": "Again.",
                "citations": [cit, {"type": "char_location", "cited_text": "x"}],
            },
        ]
    )
    answer = parse_response(msg, "claude-haiku-5-5")
    assert answer.text == "Alpha is true. Again."
    assert [(c.source, c.cited_text) for c in answer.citations] == [("chunk:5", "alpha")]
    assert answer.cost_usd == pytest.approx((1200 * 0.10 + 150 * 0.50) / 1_000_000)
    assert not answer.refused


def test_parse_response_flags_refusal() -> None:
    assert parse_response(fake_message([], stop_reason="refusal"), "claude-haiku-5-5").refused


@pytest.mark.parametrize(
    ("weights", "expected_first"),
    [
        ([1.0, 1.0], 1),  # classic RRF: agreement wins
        ([0.0, 1.0], 3),  # lexical ignored: vector order
        ([1.0, 0.0], 1),  # vector ignored: lexical order
        ([0.1, 1.0], 3),  # weak lexical vote cannot overturn the vector ranking
    ],
)
def test_weighted_rrf(weights: list[float], expected_first: int) -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60, weights=weights)
    assert fused[0][0] == expected_first


def test_weighted_rrf_drops_zero_weight_lists_and_validates() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([[9], [3, 4]], weights=[0.0, 1.0])] == [3, 4]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])
