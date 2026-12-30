"""Adaptive RAG: classify the question first, then pick the cheapest strategy that can answer it.

none   -> answer directly, no retrieval (greetings, arithmetic, general knowledge)
single -> one hybrid retrieval step
multi  -> decompose into sub-questions and retrieve iteratively, feeding each step's answer
          into the next query (handles chains like "who does X's manager report to")
"""
from rag_core import prompts
from rag_core.index import reciprocal_rank_fusion
from rag_core.llm import first_word, parse_json_list
from rag_core.pattern import Pattern
from rag_core.types import Chunk, RagResult


class AdaptiveRAG(Pattern):
    order = 7
    name = "adaptive"
    title = "Adaptive RAG"
    summary = "Route each question by complexity: no retrieval, single-step retrieval, or iterative multi-step."
    max_hops = 3

    def _hybrid(self, query: str, k: int) -> list[Chunk]:
        fused = reciprocal_rank_fusion([self.kb.bm25.search(query, 8), self.retrieve(query, 8)], k=k)
        return [h.chunk for h in fused]

    def _run(self, question: str, result: RagResult) -> None:
        route = first_word(self.llm.generate("route", prompts.route(question), question=question))
        result.steps.append(f"route -> {route or 'single'}")

        if route == "none":
            result.retrieved = False
            result.answer = self.llm.generate("answer_direct", prompts.answer_direct(question), question=question)
            result.steps.append("answer directly, no retrieval")
            return

        if route != "multi":
            result.contexts = self._hybrid(question, self.top_k)
            result.steps.append("single-step hybrid retrieval: " + ", ".join(c.id for c in result.contexts))
            result.answer = self.generate_answer(question, result.contexts)
            return

        subs = [s for s in parse_json_list(self.llm.generate("decompose", prompts.decompose(question), question=question))
                if isinstance(s, str)] or [question]
        result.steps.append(f"decompose into {len(subs)} sub-questions")
        contexts: list[Chunk] = []
        notes = ""
        for hop, sub in enumerate(subs[: self.max_hops], start=1):
            query = f"{sub} {notes}".strip()
            for c in self._hybrid(query, 3):
                if c not in contexts:
                    contexts.append(c)
            partial = self.generate_answer(sub if hop == 1 else query, contexts)
            if partial != prompts.IDK:
                notes = f"{notes} {partial}".strip()
            result.steps.append(f"hop {hop}: retrieve for '{query[:60]}' -> {len(contexts)} chunks so far")
        result.contexts = contexts
        result.answer = self.generate_answer(question, contexts)
        result.steps.append("combine all hops into the final answer")
