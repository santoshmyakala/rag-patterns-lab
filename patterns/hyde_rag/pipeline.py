"""HyDE (Hypothetical Document Embeddings): the LLM writes a fake answer passage first, and that
passage, which looks like the documents, is embedded for search instead of the short question."""
import numpy as np

from rag_core import prompts
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import RagResult


class HyDERAG(Pattern):
    order = 4
    name = "hyde"
    title = "HyDE RAG"
    summary = "Generate a hypothetical answer passage, embed it, and search with that vector."
    question_weight = 0.3  # keep a little of the original question so the search does not drift

    def _run(self, question: str, result: RagResult) -> None:
        passage = self.llm.generate("hyde", prompts.hyde(question), question=question)
        result.steps.append(f"hypothetical document: {passage[:80]}...")
        vecs = self.kb.embedder.embed([passage, question])
        v = (1 - self.question_weight) * vecs[0] + self.question_weight * vecs[1]
        v = v / (np.linalg.norm(v) or 1.0)
        with span("rag.retrieve", {"rag.retriever": "vector-hyde"}):
            hits = self.kb.vector.search_vector(v, self.top_k)
        result.contexts = [h.chunk for h in hits]
        result.steps.append("vector search with hypothetical-document embedding: " + ", ".join(c.id for c in result.contexts))
        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer from the real chunks (never from the hypothetical one)")
