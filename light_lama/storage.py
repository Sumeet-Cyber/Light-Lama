"""Safe file saving and appending inside the designated output directory."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from light_lama.retriever import RetrievedChunk

_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_MULTI_DOT_RE = re.compile(r"\.{2,}")


@dataclass
class SavedAnswerPayload:
    """Data required to format and save a Q&A answer."""

    question: str
    model: str
    verdict: str
    answer: str
    sources: list[RetrievedChunk]
    searched_files: list[str]
    timestamp: datetime | None = None


def sanitize_filename(name: str) -> str:
    """Sanitize a user-supplied filename and force a .txt extension.

    Strips path separators, '..', and unsafe characters.
    Raises ValueError if no valid filename remains.
    """
    if not isinstance(name, str):
        raise ValueError("Filename must be a string.")

    cleaned = name.strip().replace("\x00", "")
    # Remove path separators and parent-directory traversal sequences.
    cleaned = cleaned.replace("/", "").replace("\\", "")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "")

    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = _UNSAFE_CHARS_RE.sub("", cleaned)
    cleaned = _MULTI_DOT_RE.sub(".", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned)
    cleaned = cleaned.strip("._-")

    if not cleaned:
        raise ValueError("Invalid filename: no safe characters remaining.")

    if cleaned.lower().endswith(".txt"):
        stem = cleaned[:-4].strip("._-")
        if not stem:
            raise ValueError("Invalid filename: empty stem.")
        return f"{stem}.txt"

    return f"{cleaned}.txt"


def default_answer_filename(now: datetime | None = None) -> str:
    """Generate default answer filename answer_YYYYMMDD_HHMMSS.txt."""
    ts = now or datetime.now()
    return f"answer_{ts.strftime('%Y%m%d_%H%M%S')}.txt"


def resolve_output_path(
    output_dir: Path,
    name: str | None = None,
    now: datetime | None = None,
) -> Path:
    """Resolve a sanitized target path strictly inside output_dir."""
    base = output_dir.expanduser().resolve()
    filename = default_answer_filename(now) if name is None else sanitize_filename(name)
    candidate = (base / filename).resolve()
    if not candidate.is_relative_to(base) or candidate.parent != base:
        raise ValueError(f"Refusing to write outside output directory: {candidate}")
    return candidate


def list_output_files(output_dir: Path) -> list[str]:
    """List existing .txt files inside output_dir for tab-completion."""
    base = output_dir.expanduser()
    if not base.exists() or not base.is_dir():
        return []
    return sorted(
        (p.name for p in base.iterdir() if p.is_file() and p.suffix.lower() == ".txt"),
        key=str.lower,
    )


def format_saved_document(payload: SavedAnswerPayload) -> str:
    """Format an answer with its metadata header for saving."""
    ts = payload.timestamp or datetime.now()
    source_files = sorted({c.filename for c in payload.sources}) or list(payload.searched_files)
    source_files_str = ", ".join(source_files) if source_files else "(none)"

    lines = [
        f"Date: {ts.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Question: {payload.question}",
        f"Model: {payload.model}",
        f"Verdict: {payload.verdict}",
        f"Source files: {source_files_str}",
        "---",
        "",
        payload.answer.strip(),
    ]

    if payload.sources:
        lines.extend(["", "Sources used:"])
        for chunk in payload.sources:
            lines.append(f"- {chunk.filename}#{chunk.chunk_index} (score: {chunk.score:.2f})")

    lines.append("")
    return "\n".join(lines)


def save_answer(
    output_dir: Path,
    payload: SavedAnswerPayload,
    name: str | None = None,
    confirm_overwrite: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Save the answer to output_dir. Never overwrites without confirmation."""
    base = output_dir.expanduser()
    base.mkdir(parents=True, exist_ok=True)
    target = resolve_output_path(base, name=name, now=payload.timestamp)

    if target.exists():
        if confirm_overwrite is None or not confirm_overwrite(target):
            return None

    content = format_saved_document(payload)
    target.write_text(content, encoding="utf-8")
    return target


def append_answer(
    output_dir: Path,
    payload: SavedAnswerPayload,
    name: str,
    confirm_create: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Append the answer to an existing file in output_dir."""
    base = output_dir.expanduser()
    base.mkdir(parents=True, exist_ok=True)
    target = resolve_output_path(base, name=name, now=payload.timestamp)

    if not target.exists():
        if confirm_create is None or not confirm_create(target):
            return None
        target.write_text(format_saved_document(payload), encoding="utf-8")
        return target

    existing = target.read_text(encoding="utf-8")
    if existing and not existing.endswith("\n"):
        separator = "\n\n"
    elif existing.endswith("\n") and not existing.endswith("\n\n"):
        separator = "\n"
    else:
        separator = ""

    target.write_text(existing + separator + format_saved_document(payload), encoding="utf-8")
    return target
