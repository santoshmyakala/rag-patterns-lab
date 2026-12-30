"""Naive RAG: embed the question, take the top-k chunks, answer from them. The baseline."""
from rag_core.pattern import Pattern
from rag_core.types import RagResult


class NaiveRAG(Pattern):
    order = 1
    name = "naive"
    title = "Naive RAG"
    summary = "Embed the question, retrieve the top-k chunks by vector similarity, answer from them."

    def _run(self, question: str, result: RagResult) -> None:
        hits = self.retrieve(question)
        result.steps.append(f"vector search top-{self.top_k}: " + ", ".join(h.chunk.id for h in hits))
        result.contexts = [h.chunk for h in hits]
        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer from retrieved chunks")
