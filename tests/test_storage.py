"""Unit tests for safe output filename sanitization and file saving."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from light_lama.retriever import RetrievedChunk
from light_lama.storage import (
    SavedAnswerPayload,
    append_answer,
    format_saved_document,
    resolve_output_path,
    sanitize_filename,
    save_answer,
)


def test_sanitize_filename_strips_traversal_and_forces_txt():
    assert sanitize_filename("summary") == "summary.txt"
    assert sanitize_filename("summary.txt") == "summary.txt"
    assert sanitize_filename("summary.TXT") == "summary.txt"
    assert sanitize_filename("../../etc/passwd") == "etcpasswd.txt"
    assert sanitize_filename("my notes / v1 *?") == "my_notes_v1.txt"
    assert sanitize_filename("..\\..\\secret\\out") == "secretout.txt"


def test_sanitize_filename_rejects_empty_names():
    for bad in ("", "   ", "...", "/", "\\", "..\\..", "!!!"):
        with pytest.raises(ValueError):
            sanitize_filename(bad)


def test_resolve_output_path_stays_inside_output_dir(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    target = resolve_output_path(out_dir, name="../../escape_attempt")
    assert target.parent == out_dir.resolve()
    assert target.name == "escape_attempt.txt"


def test_save_answer_respects_overwrite_confirmation(tmp_path: Path):
    out_dir = tmp_path / "output"
    payload = SavedAnswerPayload(
        question="What is X?",
        model="qwen3:4b",
        verdict="FOUND",
        answer="X is local [a.txt#1].",
        sources=[RetrievedChunk("a.txt", 1, "X is local", 0.91)],
        searched_files=["a.txt"],
        timestamp=datetime(2026, 12, 6, 16, 0, 0),
    )

    first = save_answer(out_dir, payload, name="report")
    assert first is not None and first.exists()
    content = first.read_text(encoding="utf-8")
    assert "Date: 2026-12-06 16:00:00" in content
    assert "Question: What is X?" in content
    assert "Model: qwen3:4b" in content
    assert "Verdict: FOUND" in content
    assert "Source files: a.txt" in content

    # Existing file must NOT be overwritten if confirmation returns False.
    payload2 = SavedAnswerPayload(
        question="New?",
        model="qwen3:4b",
        verdict="FOUND",
        answer="Overwrite attempt",
        sources=[],
        searched_files=["a.txt"],
    )
    declined = save_answer(out_dir, payload2, name="report", confirm_overwrite=lambda _: False)
    assert declined is None
    assert "X is local" in first.read_text(encoding="utf-8")

    # Overwrites only when confirmed.
    accepted = save_answer(out_dir, payload2, name="report", confirm_overwrite=lambda _: True)
    assert accepted == first
    assert "Overwrite attempt" in first.read_text(encoding="utf-8")


def test_append_answer_appends_to_existing_file(tmp_path: Path):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    target = out_dir / "log.txt"
    target.write_text("Initial entry\n", encoding="utf-8")

    payload = SavedAnswerPayload(
        question="Follow up?",
        model="qwen3:4b",
        verdict="PARTIAL",
        answer="Partial details.",
        sources=[],
        searched_files=["a.txt"],
        timestamp=datetime(2026, 12, 6, 16, 5, 0),
    )
    res = append_answer(out_dir, payload, name="log")
    assert res == target
    text = target.read_text(encoding="utf-8")
    assert text.startswith("Initial entry\n")
    assert "Question: Follow up?" in text
    assert format_saved_document(payload).strip() in text
