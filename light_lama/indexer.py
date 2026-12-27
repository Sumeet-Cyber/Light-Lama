"""Document loading, paragraph-aware chunking, embedding, and disk caching."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn

from light_lama.config import AppConfig

SUPPORTED_EXTENSIONS = {".txt", ".md"}
LARGE_FILE_WORD_WARNING = 6000
EMBED_BATCH_SIZE = 32


@dataclass(frozen=True)
class Chunk:
    """A single text chunk from an input document."""

    filename: str
    chunk_index: int
    text: str
    word_count: int


@dataclass
class FileRecord:
    """Indexed representation of a single input document."""

    filename: str
    path: Path
    word_count: int
    mtime_ns: int
    content_hash: str
    chunks: list[Chunk]
    embeddings: np.ndarray  # shape (N, D), dtype float32
    oversized: bool = False
    from_cache: bool = False


def read_text_with_fallback(path: Path) -> tuple[str, str]:
    """Read file text trying UTF-8 first, falling back to Latin-1.

    Returns (text, encoding_used).
    """
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def compute_content_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_words(text: str) -> int:
    """Count whitespace-delimited words in text."""
    return len(text.split())


def list_input_files(input_dir: Path) -> list[Path]:
    """List .txt and .md files in input_dir (non-recursive), sorted by name."""
    if not input_dir.exists() or not input_dir.is_dir():
        return []
    files = [
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _slice_word_stream(
    words: list[str],
    chunk_size: int,
    overlap: int,
) -> tuple[list[str], list[str]]:
    """Split a long list of words into chunk_size windows with overlap.

    Returns (chunk_texts, trailing_overlap_words).
    """
    if not words:
        return [], []
    step = max(1, chunk_size - overlap)
    texts: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        end = min(start + chunk_size, total)
        texts.append(" ".join(words[start:end]))
        if end >= total:
            break
        start += step
    tail = words[-overlap:] if overlap > 0 else []
    return texts, tail


def chunk_text(
    text: str,
    filename: str,
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[Chunk]:
    """Split text into ~chunk_size word chunks with ~overlap words, preferring paragraph boundaries."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_words = 0
    has_fresh_content = False

    def emit(chunk_str: str) -> None:
        wc = len(chunk_str.split())
        if wc == 0:
            return
        chunks.append(
            Chunk(
                filename=filename,
                chunk_index=len(chunks) + 1,
                text=chunk_str,
                word_count=wc,
            )
        )

    for para in paragraphs:
        para_words = para.split()
        para_wc = len(para_words)

        if para_wc > chunk_size:
            prefix_words: list[str] = []
            if has_fresh_content and current_parts:
                emitted = "\n\n".join(current_parts)
                emit(emitted)
                if overlap > 0:
                    prefix_words = emitted.split()[-overlap:]
            elif current_parts:
                prefix_words = " ".join(current_parts).split()

            combined = prefix_words + para_words
            sliced_texts, tail_words = _slice_word_stream(combined, chunk_size, overlap)
            for s in sliced_texts:
                emit(s)

            current_parts = [" ".join(tail_words)] if tail_words else []
            current_words = len(tail_words)
            has_fresh_content = False
            continue

        if has_fresh_content and (current_words + para_wc > chunk_size):
            emitted = "\n\n".join(current_parts)
            emit(emitted)
            tail_words = emitted.split()[-overlap:] if overlap > 0 else []
            max_tail = max(0, chunk_size - para_wc)
            if len(tail_words) > max_tail:
                tail_words = tail_words[-max_tail:] if max_tail > 0 else []

            current_parts = ([" ".join(tail_words)] if tail_words else []) + [para]
            current_words = len(tail_words) + para_wc
            has_fresh_content = True
        else:
            current_parts.append(para)
            current_words += para_wc
            has_fresh_content = True

    if has_fresh_content and current_parts:
        emit("\n\n".join(current_parts))

    return chunks


def _cache_paths(cache_dir: Path, filename: str) -> tuple[Path, Path]:
    key = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{key}.json", cache_dir / f"{key}.npz"


def _load_cached_record(
    path: Path,
    mtime_ns: int,
    content_hash: str,
    word_count: int,
    config: AppConfig,
) -> FileRecord | None:
    meta_path, vec_path = _cache_paths(config.cache_path, path.name)
    if not meta_path.exists() or not vec_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("filename") != path.name
            or meta.get("mtime_ns") != mtime_ns
            or meta.get("content_hash") != content_hash
            or meta.get("embedding_model") != config.embedding_model
            or meta.get("chunk_size") != config.chunk_size
            or meta.get("chunk_overlap") != config.chunk_overlap
        ):
            return None
        chunks_data = meta.get("chunks", [])
        chunks = [
            Chunk(
                filename=path.name,
                chunk_index=int(c["chunk_index"]),
                text=str(c["text"]),
                word_count=int(c["word_count"]),
            )
            for c in chunks_data
        ]
        with np.load(vec_path, allow_pickle=False) as data:
            embeddings = np.array(data["embeddings"], dtype=np.float32)
        if len(chunks) == 0:
            embeddings = np.zeros((0, 0), dtype=np.float32)
        elif embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            return None
        return FileRecord(
            filename=path.name,
            path=path,
            word_count=word_count,
            mtime_ns=mtime_ns,
            content_hash=content_hash,
            chunks=chunks,
            embeddings=embeddings,
            oversized=word_count > LARGE_FILE_WORD_WARNING,
            from_cache=True,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _save_cached_record(record: FileRecord, config: AppConfig) -> None:
    config.cache_path.mkdir(parents=True, exist_ok=True)
    meta_path, vec_path = _cache_paths(config.cache_path, record.filename)
    meta = {
        "filename": record.filename,
        "mtime_ns": record.mtime_ns,
        "content_hash": record.content_hash,
        "embedding_model": config.embedding_model,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "word_count": record.word_count,
        "chunks": [
            {
                "chunk_index": c.chunk_index,
                "text": c.text,
                "word_count": c.word_count,
            }
            for c in record.chunks
        ],
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    np.savez(vec_path, embeddings=record.embeddings.astype(np.float32))


def embed_texts(
    client: Any,
    model: str,
    texts: list[str],
    on_batch: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Embed a list of text strings using the Ollama client in memory-friendly batches."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.embed(model=model, input=batch)
        batch_vecs = response["embeddings"] if isinstance(response, dict) else response.embeddings
        vectors.extend(batch_vecs)
        if on_batch is not None:
            on_batch(len(batch))

    return np.asarray(vectors, dtype=np.float32)


class IndexManager:
    """Manages loading, chunking, embedding, and caching of input documents."""

    def __init__(self, config: AppConfig, client: Any, console: Console | None = None) -> None:
        self.config = config
        self.client = client
        self.console = console
        self.records: dict[str, FileRecord] = {}

    def scan_file_word_counts(self) -> list[tuple[Path, int]]:
        """Read input files and return (path, word_count) without embedding."""
        results: list[tuple[Path, int]] = []
        for path in list_input_files(self.config.input_path):
            text, _ = read_text_with_fallback(path)
            results.append((path, count_words(text)))
        return results

    def sync_files(
        self,
        target_filenames: list[str] | None = None,
        force: bool = False,
        show_progress: bool = True,
    ) -> tuple[dict[str, FileRecord], list[str]]:
        """Load and index target input files (or all input files), re-embedding only changed ones.

        Returns (records_by_filename, warnings).
        """
        all_paths = list_input_files(self.config.input_path)
        current_names = {p.name for p in all_paths}

        # Prune deleted files from in-memory map.
        for stale in list(self.records.keys()):
            if stale not in current_names:
                del self.records[stale]

        if target_filenames is not None:
            wanted = set(target_filenames)
            paths = [p for p in all_paths if p.name in wanted]
        else:
            paths = all_paths

        warnings: list[str] = []
        pending_embed: list[tuple[Path, int, str, int, list[Chunk]]] = []

        for path in paths:
            stat = path.stat()
            mtime_ns = stat.st_mtime_ns
            content_hash = compute_content_hash(path)

            existing = self.records.get(path.name)
            if (
                not force
                and existing is not None
                and existing.mtime_ns == mtime_ns
                and existing.content_hash == content_hash
            ):
                if existing.oversized:
                    warnings.append(
                        f"{path.name} has {existing.word_count:,} words (exceeds {LARGE_FILE_WORD_WARNING:,}); processing anyway."
                    )
                continue

            text, encoding_used = read_text_with_fallback(path)
            wc = count_words(text)
            if wc > LARGE_FILE_WORD_WARNING:
                warnings.append(
                    f"{path.name} has {wc:,} words (exceeds {LARGE_FILE_WORD_WARNING:,}); processing anyway."
                )

            if not force:
                cached = _load_cached_record(path, mtime_ns, content_hash, wc, self.config)
                if cached is not None:
                    self.records[path.name] = cached
                    continue

            chunks = chunk_text(
                text,
                filename=path.name,
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
            )
            if not chunks:
                empty_rec = FileRecord(
                    filename=path.name,
                    path=path,
                    word_count=wc,
                    mtime_ns=mtime_ns,
                    content_hash=content_hash,
                    chunks=[],
                    embeddings=np.zeros((0, 0), dtype=np.float32),
                    oversized=wc > LARGE_FILE_WORD_WARNING,
                    from_cache=False,
                )
                self.records[path.name] = empty_rec
                _save_cached_record(empty_rec, self.config)
                warnings.append(f"{path.name} is empty (0 chunks).")
                continue

            if encoding_used != "utf-8":
                warnings.append(f"{path.name} decoded as {encoding_used} (not valid UTF-8).")

            pending_embed.append((path, mtime_ns, content_hash, wc, chunks))

        if pending_embed:
            total_chunks = sum(len(item[4]) for item in pending_embed)
            if show_progress and self.console is not None:
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    console=self.console,
                    transient=True,
                ) as progress:
                    task = progress.add_task("Indexing chunks", total=total_chunks)
                    for path, mtime_ns, content_hash, wc, chunks in pending_embed:
                        progress.update(task, description=f"Embedding {path.name}")
                        vecs = embed_texts(
                            self.client,
                            self.config.embedding_model,
                            [c.text for c in chunks],
                            on_batch=lambda n: progress.advance(task, n),
                        )
                        rec = FileRecord(
                            filename=path.name,
                            path=path,
                            word_count=wc,
                            mtime_ns=mtime_ns,
                            content_hash=content_hash,
                            chunks=chunks,
                            embeddings=vecs,
                            oversized=wc > LARGE_FILE_WORD_WARNING,
                            from_cache=False,
                        )
                        self.records[path.name] = rec
                        _save_cached_record(rec, self.config)
            else:
                for path, mtime_ns, content_hash, wc, chunks in pending_embed:
                    vecs = embed_texts(
                        self.client,
                        self.config.embedding_model,
                        [c.text for c in chunks],
                    )
                    rec = FileRecord(
                        filename=path.name,
                        path=path,
                        word_count=wc,
                        mtime_ns=mtime_ns,
                        content_hash=content_hash,
                        chunks=chunks,
                        embeddings=vecs,
                        oversized=wc > LARGE_FILE_WORD_WARNING,
                        from_cache=False,
                    )
                    self.records[path.name] = rec
                    _save_cached_record(rec, self.config)

        active_map = {p.name: self.records[p.name] for p in paths if p.name in self.records}
        return active_map, warnings
