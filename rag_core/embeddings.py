"""Embedders. HashingEmbedder runs offline with no model; ApiEmbedder calls any
OpenAI-compatible /embeddings endpoint (Ollama, OpenAI, vLLM...)."""
from __future__ import annotations

import hashlib
import json
import math
import urllib.request

import numpy as np

from .text import content_tokens


class HashingEmbedder:
    """Feature-hashed bag of words and bigrams with sublinear term weights.

    Not semantic, but deterministic and dependency-free: it lets every pattern and the whole
    evaluation run in CI. Swap in ApiEmbedder for real semantic search.
    """

    name = "hashing-1024"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = content_tokens(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                i, sign = self._bucket(f)
                out[row, i] += sign * (1.0 + math.log(c))
            n = np.linalg.norm(out[row])
            if n > 0:
                out[row] /= n
        return out


class ApiEmbedder:
    """OpenAI-compatible embeddings, e.g. Ollama with nomic-embed-text."""

    def __init__(self, base_url: str, model: str, api_key: str = "", batch: int = 32, timeout: float = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.batch = batch
        self.timeout = timeout
        self.name = model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            body = json.dumps({"model": self.model, "input": texts[i:i + self.batch]}).encode()
            req = urllib.request.Request(f"{self.base_url}/embeddings", data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            vectors.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return arr / norms
