"""Agentic RAG: an LLM agent decides which retrieval tool to call, how often, and when to stop.

tools: search_docs (hybrid text search) and search_graph (knowledge-graph walk)
loop:  the model calls tools, reads the results, and answers when it has enough, up to max_steps
"""
import json

from rag_core import prompts
from rag_core.graph import KnowledgeGraph
from rag_core.index import reciprocal_rank_fusion
from rag_core.llm import parse_json_list
from rag_core.pattern import Pattern
from rag_core.tracing import span
from rag_core.types import RagResult

TOOLS = [
    {"type": "function", "function": {
        "name": "search_docs",
        "description": "Search Nordlys Bank's documents (products, fees, policies). Returns the best passages.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_graph",
        "description": "Look up connected facts about products, teams, people and who reports to whom.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]


class AgenticRAG(Pattern):
    order = 9
    name = "agentic"
    title = "Agentic RAG"
    summary = "A tool-calling agent chooses between document search and graph lookup, loops, then answers."
    max_steps = 4

    def _search_docs(self, query: str, result: RagResult) -> str:
        with span("rag.tool.search_docs", {"rag.query": query}):
            fused = reciprocal_rank_fusion([self.kb.bm25.search(query, 8), self.retrieve(query, 8)], k=self.top_k)
        chunks = [h.chunk for h in fused]
        result.contexts += [c for c in chunks if c not in result.contexts]
        return "\n\n".join(c.text for c in chunks)

    def _search_graph(self, question: str, result: RagResult) -> str:
        graph = self.kb.graph
        names = parse_json_list(self.llm.generate("entities", prompts.entities(question, graph.entities),
                                                  question=question, candidates=graph.entities))
        seeds = [n for n in names if n in graph.adj]
        with span("rag.tool.search_graph", {"rag.seeds": ",".join(seeds)}):
            triples = graph.neighbourhood(seeds, hops=3) if seeds else []
        if not triples:
            return "No graph facts found."
        chunk = KnowledgeGraph.as_chunk(triples, question)
        result.contexts.append(chunk)
        return chunk.text

    def _run(self, question: str, result: RagResult) -> None:
        messages = [{"role": "system", "content": prompts.AGENT_SYSTEM}, {"role": "user", "content": question}]
        for step in range(1, self.max_steps + 1):
            msg = self.llm.chat_tools(messages, TOOLS, question=question)
            calls = msg.get("tool_calls") or []
            if not calls:
                result.answer = (msg.get("content") or "").strip() or prompts.IDK
                result.steps.append(f"step {step}: answer")
                return
            messages.append(msg)
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name == "search_docs":
                    out = self._search_docs(args.get("query", question), result)
                elif name == "search_graph":
                    out = self._search_graph(args.get("question", question), result)
                else:
                    out = f"Unknown tool {name}"
                result.steps.append(f"step {step}: {name}({json.dumps(args)[:60]})")
                messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{step}"), "name": name, "content": out})
        result.answer = prompts.IDK
        result.steps.append("max steps reached -> abstain")
