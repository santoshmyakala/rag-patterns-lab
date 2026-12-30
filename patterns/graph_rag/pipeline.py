"""Graph RAG: retrieve facts from a knowledge graph instead of (or as well as) text chunks.

index time: entities and relations are extracted from the documents into a graph
query time: find the entities the question mentions, walk their neighbourhood a few hops,
            and give the connected facts to the LLM together with the best text chunks

Strong where the answer is spread over several documents and joined by relations
(product -> owning team -> team lead -> manager), which plain similarity search rarely returns together.
"""
from rag_core import prompts
from rag_core.graph import KnowledgeGraph
from rag_core.llm import parse_json_list
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import RagResult


class GraphRAG(Pattern):
    order = 8
    name = "graph"
    title = "Graph RAG"
    summary = "Find the question's entities in a knowledge graph, walk their relations, answer from the connected facts."
    hops = 3
    text_k = 2

    def _run(self, question: str, result: RagResult) -> None:
        graph = self.kb.graph
        names = parse_json_list(self.llm.generate("entities", prompts.entities(question, graph.entities),
                                                  question=question, candidates=graph.entities))
        seeds = [n for n in names if n in graph.adj]
        result.steps.append(f"entity linking -> {seeds or 'none'}")

        contexts = []
        if seeds:
            with span("rag.retrieve", {"rag.retriever": "graph", "rag.seeds": ",".join(seeds)}):
                triples = graph.neighbourhood(seeds, hops=self.hops)
            contexts.append(KnowledgeGraph.as_chunk(triples, question))
            result.steps.append(f"graph walk {self.hops} hops -> {len(triples)} facts")

        text = [h.chunk for h in self.retrieve(question, self.text_k)]
        contexts += text
        result.steps.append(f"plus top-{self.text_k} text chunks for detail")
        result.contexts = contexts
        result.answer = self.generate_answer(question, contexts)
        result.steps.append("generate answer from graph facts + text")
