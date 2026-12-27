"""Prompt construction, Ollama streaming generation, and verdict parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import ollama

from light_lama.config import AppConfig
from light_lama.retriever import RetrievedChunk

VERDICT_FOUND = "FOUND"
VERDICT_PARTIAL = "PARTIAL"
VERDICT_NOT_FOUND = "NOT FOUND"
VERDICT_UNVERIFIED = "UNVERIFIED"

_VERDICT_LINE_RE = re.compile(
    r"^\s*VERDICT\s*:\s*(FOUND|PARTIAL|NOT\s+FOUND)\s*$",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = """You are Light-lama, a strict document-grounded assistant.

Rules you MUST follow without exception:
1. Answer ONLY using facts explicitly stated in the Context excerpts provided in the user's message. NEVER use outside knowledge, prior training facts, or guesswork.
2. The VERY FIRST LINE of your reply MUST be exactly one of:
VERDICT: FOUND
VERDICT: PARTIAL
VERDICT: NOT FOUND
3. Choose VERDICT: FOUND only if the provided Context fully supports your answer to the question.
4. Choose VERDICT: PARTIAL if the Context answers only part of the question; explicitly state which parts are supported by the Context and which parts are NOT supported.
5. Choose VERDICT: NOT FOUND if the Context does not contain the answer; say so plainly rather than guessing or extrapolating.
6. Cite every factual claim inline using the exact chunk tag format [filename#chunk] (for example, [notes.md#2]).
7. Prior conversation turns are provided ONLY to resolve follow-up references (such as "it" or "the second one"). Never treat prior turns as a source of facts; all facts must come from the current Context excerpts."""


@dataclass
class GenerationResult:
    """Result returned by stream_answer."""

    verdict: str
    verified: bool
    body: str
    raw_text: str
    interrupted: bool = False


def strip_think_blocks(text: str) -> str:
    """Remove leading <think>...</think> blocks if present."""
    return _THINK_BLOCK_RE.sub("", text, count=1)


def parse_verdict(raw_response: str) -> tuple[str, str, bool]:
    """Parse the required first-line verdict from a model reply.

    Returns (verdict, body_without_verdict_line, is_verified).
    If the model omits or mangles the verdict line, returns
    (VERDICT_UNVERIFIED, cleaned_text, False).
    """
    cleaned = strip_think_blocks(raw_response).lstrip("\r\n")
    if not cleaned.strip():
        return VERDICT_UNVERIFIED, "", False

    lines = cleaned.splitlines()
    first_idx = 0
    while first_idx < len(lines) and not lines[first_idx].strip():
        first_idx += 1

    if first_idx >= len(lines):
        return VERDICT_UNVERIFIED, "", False

    first_line = lines[first_idx].strip()
    match = _VERDICT_LINE_RE.match(first_line)
    if not match:
        return VERDICT_UNVERIFIED, cleaned.strip(), False

    normalized = re.sub(r"\s+", " ", match.group(1).upper())
    body = "\n".join(lines[first_idx + 1 :]).lstrip("\r\n")
    return normalized, body, True


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks for inclusion in the user prompt."""
    sections: list[str] = []
    for chunk in chunks:
        sections.append(
            f"[{chunk.filename}#{chunk.chunk_index}] (relevance: {chunk.score:.2f})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def build_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[tuple[str, str]],
    max_history_turns: int = 3,
) -> list[dict[str, str]]:
    """Build Ollama chat messages keeping only the last max_history_turns Q&A turns."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if max_history_turns > 0 and history:
        for prev_q, prev_a in history[-max_history_turns:]:
            messages.append({"role": "user", "content": prev_q})
            messages.append({"role": "assistant", "content": prev_a})

    context_block = format_context_block(chunks)
    user_content = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Remember: First line must be VERDICT: FOUND, VERDICT: PARTIAL, or VERDICT: NOT FOUND, "
        "and cite sources inline as [filename#chunk]."
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def _extract_chunk_content(event: Any) -> str:
    if isinstance(event, dict):
        msg = event.get("message") or {}
        return str(msg.get("content") or "")
    msg = getattr(event, "message", None)
    if msg is None:
        return ""
    return str(getattr(msg, "content", "") or "")


def _call_chat_stream(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    options: dict[str, Any],
) -> Any:
    """Invoke client.chat with think=False, falling back if a backend rejects think."""
    try:
        return client.chat(
            model=model,
            messages=messages,
            stream=True,
            think=False,
            options=options,
        )
    except TypeError:
        return client.chat(
            model=model,
            messages=messages,
            stream=True,
            options=options,
        )
    except ollama.ResponseError as exc:
        if "think" in str(exc).lower():
            return client.chat(
                model=model,
                messages=messages,
                stream=True,
                options=options,
            )
        raise


def stream_answer(
    client: Any,
    config: AppConfig,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[tuple[str, str]],
    on_verdict: Callable[[str, bool], None],
    on_token: Callable[[str], None],
    model_override: str | None = None,
) -> GenerationResult:
    """Stream an answer from Ollama, parsing the verdict line before streaming the body."""
    model = model_override or config.generation_model
    messages = build_messages(
        question=question,
        chunks=chunks,
        history=history,
        max_history_turns=config.max_history_turns,
    )
    options = {
        "temperature": config.temperature,
        "num_ctx": config.num_ctx,
    }

    buffer = ""
    verdict_emitted = False
    verdict = VERDICT_UNVERIFIED
    verified = False
    body_parts: list[str] = []
    raw_parts: list[str] = []
    interrupted = False

    stream = _call_chat_stream(client, model, messages, options)

    try:
        for event in stream:
            token = _extract_chunk_content(event)
            if not token:
                continue
            raw_parts.append(token)

            if verdict_emitted:
                body_parts.append(token)
                on_token(token)
                continue

            buffer += token
            # Wait if an inline <think>...</think> block is still open.
            stripped_lead = buffer.lstrip()
            if stripped_lead.lower().startswith("<think>") and "</think>" not in stripped_lead.lower():
                continue

            candidate = strip_think_blocks(buffer).lstrip("\r\n")
            if "\n" in candidate:
                verdict, initial_body, verified = parse_verdict(buffer)
                verdict_emitted = True
                on_verdict(verdict, verified)
                if initial_body:
                    body_parts.append(initial_body)
                    on_token(initial_body)
                buffer = ""
    except KeyboardInterrupt:
        interrupted = True

    if not verdict_emitted:
        verdict, initial_body, verified = parse_verdict(buffer)
        verdict_emitted = True
        on_verdict(verdict, verified)
        if initial_body:
            body_parts.append(initial_body)
            on_token(initial_body)

    full_body = "".join(body_parts).strip()
    raw_text = "".join(raw_parts)
    return GenerationResult(
        verdict=verdict,
        verified=verified,
        body=full_body,
        raw_text=raw_text,
        interrupted=interrupted,
    )
