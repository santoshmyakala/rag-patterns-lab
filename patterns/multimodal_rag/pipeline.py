"""Multimodal RAG: charts and images become searchable next to text and tables.

index time: a vision model captions every image (title, labels, every value, the trend); captions
            are embedded into the same vector index as the text and table chunks
query time: search the combined index; a hit on an image brings its caption (and the image path)
            into the context, so facts that exist only in a chart can be answered

This is the caption-then-embed design. The alternative, multimodal embeddings (for example CLIP)
that put images and text in one vector space, needs an image-capable embedding model.
"""
from rag_core.index import BM25Index, reciprocal_rank_fusion
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import RagResult


class MultimodalRAG(Pattern):
    order = 10
    name = "multimodal"
    title = "Multimodal RAG"
    summary = "Caption images with a vision model at index time, search text, tables and images together."

    def __init__(self, kb, llm):
        super().__init__(kb, llm)
        self.mm_bm25 = BM25Index(kb.chunks + kb.image_chunks)

    def _run(self, question: str, result: RagResult) -> None:
        with span("rag.retrieve", {"rag.retriever": "multimodal"}):
            dense = self.kb.mm_vector.search(question, 8)
            keyword = self.mm_bm25.search(question, 8)
        fused = reciprocal_rank_fusion([dense, keyword], k=self.top_k)
        result.contexts = [h.chunk for h in fused]
        kinds = {}
        for c in result.contexts:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        result.steps.append("search text + table + image-caption index: " +
                            ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
        images = [c.image for c in result.contexts if c.kind == "image"]
        if images:
            result.steps.append("image hits: " + ", ".join(p.rsplit("/", 1)[-1] for p in images))
        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer from text, tables and image captions")
