"""Data types shared by every pattern."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A piece of a source document. `kind` is text, table or image (caption)."""
    id: str
    doc_id: str
    title: str
    text: str
    kind: str = "text"
    image: str | None = None


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class RagResult:
    """What every pattern returns, so they can be compared side by side."""
    pattern: str
    question: str
    answer: str
    contexts: list[Chunk] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    llm_calls: int = 0
    retrieved: bool = True
    latency_ms: float = 0.0

    @property
    def sources(self) -> list[str]:
        seen: list[str] = []
        for c in self.contexts:
            if c.doc_id not in seen:
                seen.append(c.doc_id)
        return seen
