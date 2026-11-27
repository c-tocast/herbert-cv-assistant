"""Hybrid retrieval: BM25 + cosine, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25, tokenize
from .chunker import Chunk

RRF_K = 60
TOP_N = 20  # candidates per ranker
SNIPPET_CHARS_CAP = 3000  # ~800 tokens, hard cap on the injected text
MIN_BM25_SCORE = 2.0
MIN_BM25_TERMS = 2  # distinct query terms that must match
MIN_COSINE = 0.5  # bge-m3 cosine below this is treated as a miss
MIN_USEFUL_TAIL = 200  # do not squeeze a truncated snippet below this


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def cap_snippets(hits: list[Hit], max_chars: int = SNIPPET_CHARS_CAP) -> list[tuple[str, str]]:
    """[(title, text)] whose rendered size never exceeds max_chars."""
    out: list[tuple[str, str]] = []
    used = 0
    for h in hits:
        title, text = h.chunk.title, h.chunk.text
        room = max_chars - used - len(title) - 8  # "[n] " + newlines overhead
        if room < (MIN_USEFUL_TAIL if out else 1):
            break
        if len(text) > room:
            text = text[:room].rstrip()
        out.append((title, text))
        used += len(title) + len(text) + 8
    return out


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None) -> None:
        self.chunks = chunks
        self.vectors = vectors if vectors is not None and len(vectors) == len(chunks) else None
        self.bm25 = BM25([tokenize(c.embed_text) for c in chunks])

    @property
    def has_vectors(self) -> bool:
        return self.vectors is not None

    def search(self, query: str, k: int, query_vector: np.ndarray | None = None) -> list[Hit]:
        """Top-k hits above the minimal relevance (empty on a miss). Without a
        query vector (or vectors) it is BM25 only."""
        if not self.chunks or k <= 0:
            return []
        q_tokens = tokenize(query)
        q_terms = set(q_tokens)
        lexical = [
            (i, s) for i, s in self.bm25.search(q_tokens, TOP_N)
            if s >= MIN_BM25_SCORE and len(q_terms & self.bm25.tfs[i].keys()) >= MIN_BM25_TERMS
        ]
        semantic: list[tuple[int, float]] = []
        if self.vectors is not None and query_vector is not None:
            sims = self.vectors @ query_vector
            order = np.argsort(-sims, kind="stable")[:TOP_N]
            semantic = [(int(i), float(sims[i])) for i in order if sims[i] >= MIN_COSINE]
        fused = rrf([[i for i, _ in lexical], [i for i, _ in semantic]])
        return [Hit(self.chunks[i], score) for i, score in fused[:k]]
