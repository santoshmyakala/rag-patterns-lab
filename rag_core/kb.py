"""The shared knowledge base: chunks plus every index the patterns need, built once."""
from __future__ import annotations

from dataclasses import dataclass

from .corpus import DATA, chunk_documents, load_documents, load_image_chunks
from .graph import KnowledgeGraph
from .index import BM25Index, VectorIndex
from .types import Chunk


@dataclass
class KnowledgeBase:
    chunks: list[Chunk]          # text and table chunks
    image_chunks: list[Chunk]    # one caption chunk per image
    vector: VectorIndex          # dense search over text + tables
    bm25: BM25Index              # keyword search over text + tables
    mm_vector: VectorIndex       # dense search over text + tables + image captions
    graph: KnowledgeGraph
    embedder: object

    @classmethod
    def build(cls, embedder, data_dir=DATA, captioner=None, graph: KnowledgeGraph | None = None) -> "KnowledgeBase":
        chunks = chunk_documents(load_documents(data_dir))
        images = load_image_chunks(data_dir, captioner)
        return cls(
            chunks=chunks,
            image_chunks=images,
            vector=VectorIndex(embedder, chunks),
            bm25=BM25Index(chunks),
            mm_vector=VectorIndex(embedder, chunks + images),
            graph=graph or KnowledgeGraph.load(data_dir / "graph.json"),
            embedder=embedder,
        )
