"""Unit tests for document loading, chunking, and embedding cache."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from light_lama.config import AppConfig
from light_lama.indexer import (
    LARGE_FILE_WORD_WARNING,
    IndexManager,
    chunk_text,
    list_input_files,
    read_text_with_fallback,
)


class FakeEmbedClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def embed(self, model: str, input: list[str]):
        self.calls.append((model, list(input)))
        vecs = [[float(i + 1), 1.0, 0.5] for i, _ in enumerate(input)]
        return SimpleNamespace(embeddings=vecs)


def test_chunk_text_empty_and_whitespace():
    assert chunk_text("", "empty.txt") == []
    assert chunk_text("   \n\n\t  ", "empty.txt") == []


def test_chunk_text_prefers_paragraph_boundaries_and_overlap():
    p1 = " ".join(f"alpha{i}" for i in range(100))
    p2 = " ".join(f"beta{i}" for i in range(100))
    p3 = " ".join(f"gamma{i}" for i in range(100))
    text = f"{p1}\n\n{p2}\n\n{p3}"

    chunks = chunk_text(text, filename="notes.md", chunk_size=220, overlap=40)
    assert len(chunks) == 2
    assert chunks[0].filename == "notes.md"
    assert chunks[0].chunk_index == 1
    assert chunks[1].chunk_index == 2
    # First chunk contains p1 + p2 cleanly
    assert "alpha0" in chunks[0].text and "beta99" in chunks[0].text
    assert "gamma0" not in chunks[0].text
    # Second chunk starts with overlap from end of p2 and includes p3
    assert "beta60" in chunks[1].text
    assert "beta99" in chunks[1].text
    assert "gamma99" in chunks[1].text


def test_chunk_text_splits_oversized_single_paragraph():
    words = [f"w{i}" for i in range(600)]
    text = " ".join(words)

    chunks = chunk_text(text, filename="big.txt", chunk_size=250, overlap=40)
    assert len(chunks) == 3
    assert chunks[0].word_count == 250
    assert chunks[1].word_count == 250
    assert chunks[2].word_count == 180
    # Overlap check between chunk 1 and chunk 2 (words 210..249)
    c0_words = chunks[0].text.split()
    c1_words = chunks[1].text.split()
    assert c0_words[-40:] == c1_words[:40]
    assert chunks[-1].text.split()[-1] == "w599"


def test_read_text_with_latin1_fallback(tmp_path: Path):
    f = tmp_path / "latin.txt"
    f.write_bytes("Café résumé naïve".encode("latin-1"))
    text, encoding = read_text_with_fallback(f)
    assert encoding == "latin-1"
    assert "Café" in text


def test_list_input_files_non_recursive_and_filtered(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "b.MD").write_text("hi", encoding="utf-8")
    (tmp_path / "ignore.pdf").write_text("no", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "nested.txt").write_text("no", encoding="utf-8")

    found = [p.name for p in list_input_files(tmp_path)]
    assert found == ["a.txt", "b.MD"]


def test_index_manager_cache_reuse_and_reembed_on_change(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / ".cache"
    input_dir.mkdir()
    output_dir.mkdir()
    cache_dir.mkdir()

    doc = input_dir / "doc1.txt"
    doc.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")

    cfg = AppConfig(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        cache_dir=str(cache_dir),
    )
    client = FakeEmbedClient()
    mgr = IndexManager(cfg, client)

    recs1, warnings1 = mgr.sync_files(show_progress=False)
    assert "doc1.txt" in recs1
    assert warnings1 == []
    assert len(client.calls) == 1

    # Fresh IndexManager on unchanged file must hit disk cache without calling embed.
    mgr2 = IndexManager(cfg, client)
    recs2, _ = mgr2.sync_files(show_progress=False)
    assert recs2["doc1.txt"].from_cache is True
    assert len(client.calls) == 1

    # Modifying file content triggers re-embedding.
    doc.write_text("Updated content in doc1.", encoding="utf-8")
    recs3, _ = mgr2.sync_files(show_progress=False)
    assert recs3["doc1.txt"].from_cache is False
    assert len(client.calls) == 2

    # Force reindex triggers re-embedding even when unchanged.
    mgr2.sync_files(force=True, show_progress=False)
    assert len(client.calls) == 3


def test_index_manager_warns_above_6000_words(tmp_path: Path):
    input_dir = tmp_path / "input"
    cache_dir = tmp_path / ".cache"
    input_dir.mkdir()
    cache_dir.mkdir()

    big = input_dir / "huge.txt"
    big.write_text(" ".join(["word"] * (LARGE_FILE_WORD_WARNING + 50)), encoding="utf-8")

    cfg = AppConfig(input_dir=str(input_dir), output_dir=str(tmp_path / "out"), cache_dir=str(cache_dir))
    client = FakeEmbedClient()
    mgr = IndexManager(cfg, client)

    recs, warnings = mgr.sync_files(show_progress=False)
    assert "huge.txt" in recs
    assert len(recs["huge.txt"].chunks) > 1
    assert any("6,000" in w and "huge.txt" in w for w in warnings)
