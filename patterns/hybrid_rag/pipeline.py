"""Hybrid RAG: keyword search (BM25) and vector search in parallel, fused with Reciprocal Rank Fusion.

BM25 catches exact terms embeddings miss (product codes, numbers, names); vectors catch paraphrases.
"""
from rag_core.index import reciprocal_rank_fusion
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import RagResult


class HybridRAG(Pattern):
    order = 3
    name = "hybrid"
    title = "Hybrid RAG"
    summary = "BM25 keyword search and vector search in parallel, merged with Reciprocal Rank Fusion."

    def _run(self, question: str, result: RagResult) -> None:
        with span("rag.retrieve", {"rag.retriever": "bm25"}):
            keyword = self.kb.bm25.search(question, 8)
        dense = self.retrieve(question, 8)
        result.steps.append(f"BM25 top-8: {', '.join(h.chunk.id for h in keyword[:4])} ...")
        result.steps.append(f"vector top-8: {', '.join(h.chunk.id for h in dense[:4])} ...")
        fused = reciprocal_rank_fusion([keyword, dense], k=self.top_k)
        result.contexts = [h.chunk for h in fused]
        result.steps.append(f"RRF fusion top-{self.top_k}: " + ", ".join(c.id for c in result.contexts))
        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer")
