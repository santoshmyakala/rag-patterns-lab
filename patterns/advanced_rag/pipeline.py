"""Advanced RAG: improve the query before retrieval and the context after it.

pre-retrieval:  rewrite the question + generate several search queries
retrieval:      vector search for each query, merged with Reciprocal Rank Fusion
post-retrieval: LLM reranking, keep only the best chunks
"""
from rag_core import prompts
from rag_core.index import reciprocal_rank_fusion
from rag_core.llm import parse_json_list
from rag_core.pattern import Pattern
from rag_core.types import RagResult


class AdvancedRAG(Pattern):
    order = 2
    name = "advanced"
    title = "Advanced RAG"
    summary = "Query rewriting and multi-query before retrieval, fusion and LLM reranking after it."
    candidates = 8
    keep = 3

    def _run(self, question: str, result: RagResult) -> None:
        rewritten = self.llm.generate("rewrite", prompts.rewrite(question), question=question)
        queries = [q for q in parse_json_list(self.llm.generate("multi_query", prompts.multi_query(question), question=question))
                   if isinstance(q, str)]
        queries = list(dict.fromkeys([rewritten, *queries]))
        result.steps.append(f"pre-retrieval: rewrite + multi-query -> {len(queries)} queries")

        fused = reciprocal_rank_fusion([self.retrieve(q, self.candidates) for q in queries], k=self.candidates)
        result.steps.append(f"retrieval: {len(queries)} vector searches fused with RRF -> {len(fused)} candidates")

        passages = [h.chunk.text for h in fused]
        scores = parse_json_list(self.llm.generate("rerank", prompts.rerank(question, passages),
                                                   question=question, passages=passages))
        if len(scores) != len(fused):
            scores = [0.0] * len(fused)
        ranked = sorted(zip(scores, range(len(fused))), key=lambda x: (-float(x[0]), x[1]))
        result.contexts = [fused[i].chunk for _, i in ranked[:self.keep]]
        result.steps.append(f"post-retrieval: LLM rerank, keep top-{self.keep}: " + ", ".join(c.id for c in result.contexts))

        result.answer = self.generate_answer(question, result.contexts)
        result.steps.append("generate answer")
