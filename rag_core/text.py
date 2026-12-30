"""Tokenising helpers shared by BM25, the hashing embedder and the offline LLM."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an and are as at be been but by can could do does did for from had has have how i if in into is it its
me my no not of on or our so than that the their them then there these they this to up us was we were what
when where which who whom why will with would you your yours about after all also any before between both
each more most other over same should some such through under until very just much many per via
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?(?:%)?")


def tokens(text: str) -> list[str]:
    """Lower-case word and number tokens; keeps 2.85, 1,310 and 1.65% intact."""
    return _TOKEN.findall(text.lower())


def stem(t: str) -> str:
    """Very light suffix stripping so reports/report and refunds/refund match."""
    if t[0].isdigit() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens without stopwords, for matching and overlap scores."""
    return [stem(t) for t in tokens(text) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split text into sentences and list items (good enough for short product docs)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip().lstrip("-*# ").strip()
        if len(p) > 3:
            out.append(p)
    return out


def overlap(a: str, b: str) -> float:
    """Share of a's content tokens that also appear in b (0..1)."""
    ta = set(content_tokens(a))
    if not ta:
        return 0.0
    tb = set(content_tokens(b))
    return len(ta & tb) / len(ta)
