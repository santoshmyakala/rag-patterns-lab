"""Search indexes: dense vectors, BM25 keywords, and Reciprocal Rank Fusion to combine them."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import content_tokens
from .types import Chunk, Hit


class VectorIndex:
    """In-memory cosine-similarity search (vectors are L2-normalised by the embedders)."""

    def __init__(self, embedder, chunks: list[Chunk]):
        self.embedder = embedder
        self.chunks = chunks
        self.matrix = embedder.embed([c.text for c in chunks]) if chunks else np.zeros((0, 1))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        return self.search_vector(self.embedder.embed([query])[0], k)

    def search_vector(self, vector: np.ndarray, k: int = 4) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.matrix @ vector
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


class BM25Index:
    """Okapi BM25 over content tokens. Strong on exact terms: product codes, numbers, names."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(content_tokens(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = content_tokens(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [Hit(self.chunks[i], s) for s, i in scored[:k]]


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 4, c: int = 60) -> list[Hit]:
    """Merge ranked lists: score = sum of 1 / (c + rank). Robust to different score scales."""
    fused: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}
    for hits in result_lists:
        for rank, h in enumerate(hits, start=1):
            fused[h.chunk.id] = fused.get(h.chunk.id, 0.0) + 1.0 / (c + rank)
            chunk_by_id[h.chunk.id] = h.chunk
    order = sorted(fused, key=lambda cid: -fused[cid])[:k]
    return [Hit(chunk_by_id[cid], fused[cid]) for cid in order]
