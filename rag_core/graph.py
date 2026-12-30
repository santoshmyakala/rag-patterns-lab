"""A small in-memory knowledge graph for Graph RAG and Agentic RAG.

Triples come from data/graph.json (curated from the documents, used offline and in CI), or can be
extracted from the chunks with an LLM via `extract_graph`.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

from . import prompts
from .corpus import DATA
from .llm import parse_json_list
from .types import Chunk


class KnowledgeGraph:
    def __init__(self, triples: list[dict]):
        self.triples = triples
        self.adj: dict[str, list[dict]] = defaultdict(list)
        for t in triples:
            self.adj[t["s"]].append(t)
            self.adj[t["o"]].append(t)

    @classmethod
    def load(cls, path: Path = DATA / "graph.json") -> "KnowledgeGraph":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @property
    def entities(self) -> list[str]:
        return sorted(self.adj)

    def neighbourhood(self, seeds: list[str], hops: int = 2, limit: int = 25) -> list[dict]:
        """Breadth-first walk from the seed entities; returns the triples it crosses."""
        seen_nodes = set(seeds)
        out: list[dict] = []
        seen_triples = set()
        queue = deque((s, 0) for s in seeds if s in self.adj)
        while queue and len(out) < limit:
            node, depth = queue.popleft()
            for t in self.adj[node]:
                key = (t["s"], t["p"], t["o"])
                if key not in seen_triples:
                    seen_triples.add(key)
                    out.append(t)
                nxt = t["o"] if t["s"] == node else t["s"]
                if depth + 1 < hops and nxt not in seen_nodes:
                    seen_nodes.add(nxt)
                    queue.append((nxt, depth + 1))
        return out[:limit]

    @staticmethod
    def as_chunk(triples: list[dict], question: str) -> Chunk:
        lines = [f"{t['s']} {t['p']} {t['o']}." for t in triples]
        docs = sorted({t["doc"] for t in triples}) or ["graph"]
        return Chunk("graph:" + hashlib.sha1(question.encode()).hexdigest()[:8], docs[0], "Knowledge graph facts",
                     "Knowledge graph facts\n" + "\n".join(lines), kind="graph")


def extract_graph(llm, chunks: list[Chunk]) -> KnowledgeGraph:
    """Build the graph with an LLM: one extraction call per text chunk."""
    triples = []
    for c in chunks:
        if c.kind != "text":
            continue
        for item in parse_json_list(llm.generate("extract_triples", prompts.extract_triples(c.text), text=c.text)):
            if isinstance(item, list) and len(item) == 3:
                triples.append({"s": str(item[0]), "p": str(item[1]), "o": str(item[2]), "doc": c.doc_id})
    return KnowledgeGraph(triples)
