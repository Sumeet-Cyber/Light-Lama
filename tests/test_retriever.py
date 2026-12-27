"""Unit tests for similarity retrieval, grounding gate, and source awareness."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from light_lama.indexer import Chunk, FileRecord
from light_lama.retriever import (
    build_retrieval_query,
    cosine_similarities,
    extract_mentioned_files,
    retrieve,
)


def _make_record(name: str, texts: list[str], vectors: list[list[float]]) -> FileRecord:
    chunks = [
        Chunk(filename=name, chunk_index=i + 1, text=t, word_count=len(t.split()))
        for i, t in enumerate(texts)
    ]
    return FileRecord(
        filename=name,
        path=Path(f"/tmp/{name}"),
        word_count=sum(c.word_count for c in chunks),
        mtime_ns=1,
        content_hash="abc",
        chunks=chunks,
        embeddings=np.asarray(vectors, dtype=np.float32),
    )


def test_cosine_similarities_handles_zero_vectors():
    q = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    sims = cosine_similarities(q, docs)
    assert np.isclose(sims[0], 1.0)
    assert sims[1] == 0.0
    assert np.isclose(sims[2], 0.0)


def test_grounding_gate_blocks_below_threshold():
    rec = _make_record(
        "notes.txt",
        ["Apples and oranges"],
        [[0.0, 1.0, 0.0]],
    )
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    result = retrieve(query_vec, [rec], k=5, min_relevance=0.45, retrieval_query="cars")
    assert result.passed_gate is False
    assert result.best_score == 0.0
    assert result.searched_files == ["notes.txt"]


def test_retrieve_scopes_to_active_records_and_ranks_top_k():
    rec1 = _make_record(
        "alpha.txt",
        ["alpha low", "alpha high"],
        [[0.2, 0.98], [0.99, 0.1]],
    )
    rec2 = _make_record(
        "beta.txt",
        ["beta mid"],
        [[0.8, 0.6]],
    )
    query_vec = np.array([1.0, 0.0], dtype=np.float32)

    res = retrieve(query_vec, [rec1, rec2], k=2, min_relevance=0.45)
    assert res.passed_gate is True
    assert len(res.chunks) == 2
    assert res.chunks[0].filename == "alpha.txt"
    assert res.chunks[0].chunk_index == 2
    assert res.chunks[1].filename == "beta.txt"


def test_extract_mentioned_files_detects_filenames_without_false_positives():
    q1 = "What does report.txt say about budget_2026.md and e.g. 3.14 or qwen3:4b?"
    assert extract_mentioned_files(q1) == ["report.txt", "budget_2026.md"]

    q2 = "Summarize the architecture in design.pdf please."
    assert extract_mentioned_files(q2) == ["design.pdf"]


def test_build_retrieval_query_combines_followups():
    history = [("What are the deployment steps for service A?", "VERDICT: FOUND\n...")]
    assert "deployment steps" in build_retrieval_query("And what about the second one?", history)
    assert build_retrieval_query("How is PostgreSQL configured in production?", history) == (
        "How is PostgreSQL configured in production?"
    )
