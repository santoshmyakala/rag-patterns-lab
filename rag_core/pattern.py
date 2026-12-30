"""Base class for every RAG pattern."""
from __future__ import annotations

import time

from . import prompts
from .kb import KnowledgeBase
from .llm import CountingLLM
from .tracing import span
from .types import Chunk, Hit, RagResult


class Pattern:
    """Subclasses set `name`, `title`, `summary` and implement `_run`.

    `run` wraps every call with timing, an LLM-call counter and an OpenTelemetry span,
    so all patterns are measured the same way.
    """

    order = 0
    name = "base"
    title = "Base"
    summary = ""
    top_k = 4

    def __init__(self, kb: KnowledgeBase, llm):
        self.kb = kb
        self.llm = CountingLLM(llm)

    # --- shared helpers -------------------------------------------------
    def generate_answer(self, question: str, contexts: list[Chunk]) -> str:
        texts = [c.text for c in contexts]
        return self.llm.generate("answer", prompts.answer(question, texts), question=question, contexts=texts)

    def retrieve(self, query: str, k: int | None = None) -> list[Hit]:
        with span("rag.retrieve", {"rag.query": query, "rag.retriever": "vector"}):
            return self.kb.vector.search(query, k or self.top_k)

    # --- entry point ----------------------------------------------------
    def run(self, question: str) -> RagResult:
        self.llm.calls = 0
        start = time.perf_counter()
        with span(f"rag.{self.name}", {"rag.pattern": self.name, "rag.question": question}) as s:
            result = RagResult(pattern=self.name, question=question, answer="")
            self._run(question, result)
            result.llm_calls = self.llm.calls
            result.latency_ms = (time.perf_counter() - start) * 1000
            if s is not None:
                s.set_attribute("rag.llm_calls", result.llm_calls)
                s.set_attribute("rag.sources", ",".join(result.sources))
        return result

    def _run(self, question: str, result: RagResult) -> None:  # pragma: no cover - abstract
        raise NotImplementedError
