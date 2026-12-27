"""Unit tests for verdict parsing, prompt construction, and streaming."""

from __future__ import annotations

from light_lama.config import AppConfig
from light_lama.generator import (
    VERDICT_FOUND,
    VERDICT_NOT_FOUND,
    VERDICT_PARTIAL,
    VERDICT_UNVERIFIED,
    build_messages,
    parse_verdict,
    stream_answer,
)
from light_lama.retriever import RetrievedChunk


def test_parse_verdict_valid_cases():
    v, body, ok = parse_verdict("VERDICT: FOUND\nThe limit is 16 GB [spec.md#1].")
    assert v == VERDICT_FOUND
    assert ok is True
    assert body == "The limit is 16 GB [spec.md#1]."

    v2, body2, ok2 = parse_verdict("verdict: partial\nOnly CPU is mentioned [a.txt#2].")
    assert v2 == VERDICT_PARTIAL
    assert ok2 is True
    assert body2 == "Only CPU is mentioned [a.txt#2]."

    v3, body3, ok3 = parse_verdict("VERDICT: NOT FOUND\nNo mention of pricing.")
    assert v3 == VERDICT_NOT_FOUND
    assert ok3 is True
    assert body3 == "No mention of pricing."


def test_parse_verdict_strips_think_block_and_handles_missing():
    v, body, ok = parse_verdict("<think>checking context</think>\nVERDICT: FOUND\nAnswer [f.txt#1].")
    assert v == VERDICT_FOUND
    assert ok is True
    assert body == "Answer [f.txt#1]."

    v_miss, body_miss, ok_miss = parse_verdict("Here is the answer without a verdict line.")
    assert v_miss == VERDICT_UNVERIFIED
    assert ok_miss is False
    assert "without a verdict line" in body_miss


def test_build_messages_limits_history_turns():
    history = [
        ("q1", "a1"),
        ("q2", "a2"),
        ("q3", "a3"),
        ("q4", "a4"),
    ]
    chunks = [RetrievedChunk(filename="notes.txt", chunk_index=1, text="fact", score=0.88)]
    msgs = build_messages("q5", chunks, history, max_history_turns=2)

    # system + 2*2 history + current user = 6 messages
    assert len(msgs) == 6
    assert msgs[1]["content"] == "q3"
    assert msgs[3]["content"] == "q4"
    assert "[notes.txt#1]" in msgs[-1]["content"]
    assert "Question: q5" in msgs[-1]["content"]


def test_stream_answer_parses_verdict_and_streams_body():
    class FakeStreamClient:
        def chat(self, **kwargs):
            for tok in ["VERDICT: ", "FOUND\n", "Hello ", "[doc.txt#1]."]:
                yield {"message": {"content": tok}}

    seen_verdicts: list[tuple[str, bool]] = []
    seen_tokens: list[str] = []
    cfg = AppConfig()
    chunks = [RetrievedChunk(filename="doc.txt", chunk_index=1, text="Hello", score=0.9)]

    res = stream_answer(
        client=FakeStreamClient(),
        config=cfg,
        question="Say hello?",
        chunks=chunks,
        history=[],
        on_verdict=lambda v, ok: seen_verdicts.append((v, ok)),
        on_token=lambda t: seen_tokens.append(t),
    )

    assert seen_verdicts == [(VERDICT_FOUND, True)]
    assert "".join(seen_tokens) == "Hello [doc.txt#1]."
    assert res.verdict == VERDICT_FOUND
    assert res.verified is True
    assert res.interrupted is False


def test_stream_answer_handles_keyboard_interrupt():
    class InterruptingClient:
        def chat(self, **kwargs):
            yield {"message": {"content": "VERDICT: FOUND\n"}}
            yield {"message": {"content": "Partial text"}}
            raise KeyboardInterrupt

    seen_tokens: list[str] = []
    cfg = AppConfig()
    chunks = [RetrievedChunk(filename="doc.txt", chunk_index=1, text="Hello", score=0.9)]

    res = stream_answer(
        client=InterruptingClient(),
        config=cfg,
        question="Say hello?",
        chunks=chunks,
        history=[],
        on_verdict=lambda v, ok: None,
        on_token=lambda t: seen_tokens.append(t),
    )

    assert res.interrupted is True
    assert res.verdict == VERDICT_FOUND
    assert "".join(seen_tokens) == "Partial text"
