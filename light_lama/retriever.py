"""Cosine similarity retrieval, follow-up query expansion, source-awareness, and grounding gate."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from light_lama.indexer import FileRecord

# Matches explicit file references like report.txt, notes.md, budget.pdf, data.csv, etc.
# Excludes numeric decimals (e.g., 3.14) and common abbreviations (e.g., i.e.).
_FILE_REF_RE = re.compile(
    r"(?<![\w/\\])"
    r"([A-Za-z0-9_][A-Za-z0-9_.-]*\."
    r"(?:txt|md|markdown|pdf|docx?|rtf|csv|tsv|json|yaml|yml|xml|log|ini|toml|conf|cfg|rst|html|py|js|ts))"
    r"(?![\w.])",
    re.IGNORECASE,
)

_FOLLOWUP_START_RE = re.compile(
    r"^(?:and|also|what about|how about|tell me more|elaborate|explain|why|when|where|who|which)\b",
    re.IGNORECASE,
)

_PRONOUN_OR_REF_RE = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|former|latter|first|second|third|one|ones)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with its similarity score."""

    filename: str
    chunk_index: int
    text: str
    score: float


@dataclass
class RetrievalResult:
    """Result of similarity retrieval and grounding gate check."""

    chunks: list[RetrievedChunk]
    best_score: float
    passed_gate: bool
    searched_files: list[str]
    retrieval_query: str


def extract_mentioned_files(question: str) -> list[str]:
    """Return unique filenames explicitly referenced in the user's question, preserving order."""
    seen: set[str] = set()
    found: list[str] = []
    for match in _FILE_REF_RE.finditer(question):
        name = match.group(1)
        lowered = name.lower()
        if lowered not in seen:
            seen.add(lowered)
            found.append(name)
    return found


def build_retrieval_query(question: str, history: list[tuple[str, str]]) -> str:
    """Build the query text used for embedding retrieval.

    Always uses the latest question, combining with the previous user question
    when the new question looks like an ambiguous follow-up.
    """
    q = question.strip()
    if not history:
        return q
    prev_q = history[-1][0].strip()
    if not prev_q or q.lower() == prev_q.lower():
        return q
    words = q.split()
    is_followup = (
        len(words) <= 5
        or bool(_FOLLOWUP_START_RE.match(q))
        or bool(_PRONOUN_OR_REF_RE.search(q))
    )
    if is_followup:
        return f"{prev_q}\n{q}"
    return q


def cosine_similarities(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D document matrix."""
    if doc_matrix.size == 0 or doc_matrix.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    q = np.asarray(query_vec, dtype=np.float32).ravel()
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0 or not np.isfinite(q_norm):
        return np.zeros((doc_matrix.shape[0],), dtype=np.float32)

    docs = np.asarray(doc_matrix, dtype=np.float32)
    doc_norms = np.linalg.norm(docs, axis=1)
    dots = docs @ q

    sims = np.zeros((docs.shape[0],), dtype=np.float32)
    valid = (doc_norms > 0.0) & np.isfinite(doc_norms)
    sims[valid] = dots[valid] / (doc_norms[valid] * q_norm)
    return np.clip(sims, -1.0, 1.0)


def retrieve(
    query_embedding: np.ndarray,
    active_records: list[FileRecord],
    k: int,
    min_relevance: float,
    retrieval_query: str = "",
) -> RetrievalResult:
    """Rank chunks across active_records and apply the code-level grounding gate."""
    searched_files = [rec.filename for rec in active_records]
    all_chunks = []
    matrices = []

    for rec in active_records:
        if rec.chunks and rec.embeddings.size > 0:
            all_chunks.extend(rec.chunks)
            matrices.append(rec.embeddings)

    if not all_chunks or not matrices:
        return RetrievalResult(
            chunks=[],
            best_score=0.0,
            passed_gate=False,
            searched_files=searched_files,
            retrieval_query=retrieval_query,
        )

    doc_matrix = np.vstack(matrices)
    scores = cosine_similarities(query_embedding, doc_matrix)

    top_k = max(1, int(k))
    order = np.argsort(-scores, kind="mergesort")[:top_k]

    top_chunks = [
        RetrievedChunk(
            filename=all_chunks[int(idx)].filename,
            chunk_index=all_chunks[int(idx)].chunk_index,
            text=all_chunks[int(idx)].text,
            score=float(scores[int(idx)]),
        )
        for idx in order
    ]

    best_score = top_chunks[0].score if top_chunks else 0.0
    passed_gate = bool(top_chunks) and (best_score >= float(min_relevance))

    return RetrievalResult(
        chunks=top_chunks,
        best_score=best_score,
        passed_gate=passed_gate,
        searched_files=searched_files,
        retrieval_query=retrieval_query,
    )
