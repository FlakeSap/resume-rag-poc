"""In-memory vector index over resume chunks, using local fastembed embeddings."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
from fastembed import TextEmbedding

from rag.ingest import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def load_embedder() -> TextEmbedding:
    """Load the ONNX embedding model (downloaded once on first use)."""
    return TextEmbedding(EMBED_MODEL)


def split_requirements(text: str, limit: int = 25) -> list[str]:
    """Turn a job description into short retrieval queries, one per requirement.

    Uses its lines (bullets and numbering stripped), or its sentences when it is
    a single block of prose. Fragments under three words are dropped.
    """
    bullet = r"^\s*(?:[-*•·]+|\(?\d{1,2}[.)](?=\s))\s*"  # "- ", "• ", "1) ", "2. " but not "5+ years"
    lines = [re.sub(bullet, "", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if len(line.split()) >= 3]
    if len(lines) <= 1:
        lines = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", text) if len(s.split()) >= 3]
    return lines[:limit] or [text.strip()]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class ResumeIndex:
    """Chunks plus their unit-length embeddings; search is cosine similarity."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: TextEmbedding):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: TextEmbedding) -> "ResumeIndex":
        if not chunks:
            raise ValueError("No text found in the document.")
        vectors = np.array(
            list(embedder.passage_embed([c.embed_text for c in chunks])), dtype=np.float32
        )
        return cls(chunks, _normalize(vectors), embedder)

    @property
    def sections(self) -> list[str]:
        return list(dict.fromkeys(c.section for c in self.chunks))

    def _embed_queries(self, queries: list[str]) -> np.ndarray:
        vectors = np.array(list(self.embedder.query_embed(queries)), dtype=np.float32)
        return _normalize(vectors)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        return self.multi_search([query], k_per_query=k, limit=k)

    def multi_search(
        self, queries: Iterable[str], k_per_query: int = 3, limit: int = 8
    ) -> list[tuple[Chunk, float]]:
        """Top chunks for each query, merged by best score and deduplicated."""
        queries = [q.strip() for q in queries if q and q.strip()]
        if not queries:
            return []
        scores = self._embed_queries(queries) @ self.vectors.T  # (queries, chunks)
        best: dict[int, float] = {}
        for row in scores:
            for idx in np.argsort(-row)[:k_per_query]:
                best[int(idx)] = max(best.get(int(idx), -1.0), float(row[idx]))
        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [(self.chunks[i], score) for i, score in ranked]
