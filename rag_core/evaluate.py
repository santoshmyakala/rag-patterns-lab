"""Runs every pattern on the same questions and scores them the same way.

Metrics per pattern:
  accuracy    answer contains every expected fact (abstain questions: answer says "don't know")
  recall      the expected source document is in the retrieved context
  abstain     out-of-scope questions answered with "don't know" instead of a made-up answer
  llm calls   average number of LLM calls per question (a proxy for cost)
  latency     average wall-clock time per question
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import DATA
from .types import RagResult

ABSTAIN_MARKERS = ("don't know", "do not know", "not in the documents", "no information")


def load_questions(path: Path = DATA / "eval.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("\u00a0", " ").split())


def is_abstain(answer: str) -> bool:
    a = _norm(answer)
    return any(m in a for m in ABSTAIN_MARKERS)


def score(q: dict, r: RagResult) -> dict:
    answer = _norm(r.answer)
    if q.get("abstain"):
        correct = is_abstain(r.answer)
    else:
        correct = all(any(_norm(alt) in answer for alt in exp.split("|")) for exp in q["expected"]) and not is_abstain(r.answer)
    recall = None
    if q["sources"]:
        recall = any(s in r.sources for s in q["sources"])
    return {"id": q["id"], "type": q["type"], "correct": correct, "recall": recall, "llm_calls": r.llm_calls,
            "latency_ms": r.latency_ms, "answer": r.answer, "sources": r.sources, "steps": r.steps}


@dataclass
class PatternScore:
    pattern: str
    title: str
    rows: list[dict] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return sum(r["correct"] for r in self.rows) / len(self.rows)

    @property
    def recall(self) -> float:
        rs = [r["recall"] for r in self.rows if r["recall"] is not None]
        return sum(rs) / len(rs) if rs else 0.0

    def by_type(self, t: str) -> str:
        rs = [r for r in self.rows if r["type"] == t]
        return f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "-"

    @property
    def calls(self) -> float:
        return sum(r["llm_calls"] for r in self.rows) / len(self.rows)

    @property
    def latency(self) -> float:
        return sum(r["latency_ms"] for r in self.rows) / len(self.rows)


def run(patterns: dict, kb, llm, questions: list[dict]) -> list[PatternScore]:
    out = []
    for name, cls in patterns.items():
        p = cls(kb, llm)
        ps = PatternScore(name, cls.title)
        for q in questions:
            ps.rows.append(score(q, p.run(q["question"])))
        out.append(ps)
    return out


TYPES = [("single-hop", "Single"), ("exact-term", "Exact term"), ("paraphrase", "Paraphrase"), ("table", "Table"),
         ("multi-hop", "Multi-hop"), ("multi-part", "Multi-part"), ("image", "Image"), ("no-retrieval", "No retrieval"),
         ("out-of-scope", "Abstain")]


def markdown(scores: list[PatternScore], label: str) -> str:
    head = ["Pattern", "Accuracy", "Source recall", *[t for _, t in TYPES], "LLM calls / q"]
    lines = [f"Mode: {label}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in scores:
        cells = [s.title, f"{s.accuracy:.0%}", f"{s.recall:.0%}", *[s.by_type(t) for t, _ in TYPES], f"{s.calls:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
