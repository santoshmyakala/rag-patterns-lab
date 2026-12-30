"""Corrective RAG (CRAG): grade what was retrieved before using it.

correct   -> at least two relevant chunks: use only the relevant ones
ambiguous -> one relevant chunk: keep it and add results from a corrective search
incorrect -> nothing relevant: rewrite the query and run the corrective search

The corrective search here is a rewritten-query keyword search over the same corpus. In the
original paper it is a web search; plug one in through `fallback_search`.
"""
from rag_core import prompts
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import Chunk, RagResult


class CorrectiveRAG(Pattern):
    order = 5
    name = "corrective"
    title = "Corrective RAG"
    summary = "Grade retrieved chunks; if they are weak, rewrite the query and search again, or abstain."

    def fallback_search(self, query: str) -> list[Chunk]:
        with span("rag.retrieve", {"rag.retriever": "corrective-bm25"}):
            return [h.chunk for h in self.kb.bm25.search(query, self.top_k)]

    def _relevant(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        return [c for c in chunks
                if self.llm.generate("grade", prompts.grade(question, c.text), question=question, context=c.text).lower().startswith("y")]

    def _run(self, question: str, result: RagResult) -> None:
        first = [h.chunk for h in self.retrieve(question)]
        relevant = self._relevant(question, first)
        state = "correct" if len(relevant) >= 2 else "ambiguous" if relevant else "incorrect"
        result.steps.append(f"retrieve {len(first)} chunks, grade each: {len(relevant)} relevant -> {state}")

        if state != "correct":
            query = self.llm.generate("rewrite", prompts.rewrite(question), question=question)
            extra = [c for c in self._relevant(question, self.fallback_search(query)) if c not in relevant]
            result.steps.append(f"corrective search with rewritten query: {len(extra)} more relevant chunks")
            relevant += extra

        if not relevant:
            result.answer = prompts.IDK
            result.steps.append("no relevant knowledge found -> abstain")
            return
        result.contexts = relevant[: self.top_k]
        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer from graded chunks only")
