"""LLM clients.

Every call goes through `generate(task, prompt, **data)`:
- ApiLLM sends `prompt` to any OpenAI-compatible chat API (Ollama, OpenAI, vLLM...).
- OfflineLLM ignores the prompt and uses `data` with simple, deterministic rules (extractive answers,
  keyword-overlap grading). It needs no model, so the patterns, tests and evaluation run in CI.
  It shows how each pattern *flows*; answer quality needs a real model.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.request
from pathlib import Path

from . import prompts
from .text import content_tokens, overlap, sentences, stem


def parse_json_list(text: str) -> list:
    """Pull the first JSON list out of a model reply; tolerant of code fences and prose."""
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        value = json.loads(m.group(0))
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def first_word(text: str) -> str:
    m = re.search(r"[a-zA-Z]+", text)
    return m.group(0).lower() if m else ""


class ApiLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "", vision_model: str | None = None,
                 timeout: float = 180):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.vision_model = vision_model
        self.api_key = api_key
        self.timeout = timeout
        self.name = model

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def generate(self, task: str, prompt: str, system: str = prompts.SYSTEM, **_data) -> str:
        data = self._post({"model": self.model, "temperature": 0,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
        return (data["choices"][0]["message"].get("content") or "").strip()

    def chat_tools(self, messages: list[dict], tools: list[dict], **_data) -> dict:
        data = self._post({"model": self.model, "temperature": 0, "messages": messages, "tools": tools})
        return data["choices"][0]["message"]

    def describe_image(self, path: Path) -> str:
        if not self.vision_model:
            raise RuntimeError("Set RAG_VISION_MODEL (for example llava or gpt-4o-mini) to caption images")
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        data = self._post({"model": self.vision_model, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompts.caption()},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]})
        return (data["choices"][0]["message"].get("content") or "").strip()


# Small synonym table so the offline model can "rewrite" queries the way an LLM would.
SYNONYMS = {
    "lost": "lost stolen card freeze block",
    "stolen": "stolen lost card freeze block unauthorised",
    "abroad": "foreign currency transaction fee",
    "overseas": "foreign currency transaction fee",
    "send": "transfer payment",
    "international": "international swift sepa transfer",
    "boss": "reports to head",
    "manager": "reports to head",
    "charge": "fee cost",
    "price": "fee cost",
    "rate": "interest rate",
    "save": "savings account interest",
    "house": "mortgage loan home",
    "early": "before maturity withdrawal fee",
    "leader": "lead led",
    "lead": "led",
    "own": "owned",
    "mature": "maturity",
    "handle": "handled",
}

DOMAIN = set("""nordlys bank card cards debit gold credit savings flex fixed mortgage loan amortisation interest rate fee fees
transfer transfers sepa swift fraud refund refunds unauthorised freeze app account accounts team teams reports head
chief officer policy limit liability release version currency foreign ltv maturity withdrawal deposit cashback
support line wait phone chat share price insurance""".split())
DOMAIN = {stem(w) for w in DOMAIN}
# Words that appear everywhere in this corpus and say nothing about relevance.
GENERIC = {stem(w) for w in "nordlys bank account offer".split()}


class OfflineLLM:
    """Deterministic stand-in for an LLM. See module docstring."""

    name = "offline-rules"

    def __init__(self, relevance_threshold: float = 0.34):
        self.threshold = relevance_threshold

    # --- helpers
    @staticmethod
    def _expand(q: str) -> str:
        extra = [SYNONYMS[t] for t in content_tokens(q) if t in SYNONYMS]
        return " ".join([q, *extra])

    @staticmethod
    def _weighted_overlap(q_tokens: set[str], s: str) -> float:
        """Like overlap(), but numbers and codes (q1, 2025, gold) count three times: they carry the meaning."""
        if not q_tokens:
            return 0.0
        st = set(content_tokens(s))
        w = {t: (3.0 if any(ch.isdigit() for ch in t) else 1.0) for t in q_tokens}
        return sum(v for t, v in w.items() if t in st) / sum(w.values())

    def _best_sentences(self, question: str, contexts: list[str], n: int = 3) -> list[tuple[float, str]]:
        q = set(content_tokens(self._expand(question)))
        scored, seen = [], set()
        for c in contexts:
            for s in sentences(c):
                if (" > " in s and len(s.split()) < 8) or s.endswith("(image)") or s in seen:
                    continue  # skip repeated section headings and image titles
                seen.add(s)
                scored.append((self._weighted_overlap(q, s) + 0.01 * len(q & set(content_tokens(s))), s))
        scored.sort(key=lambda x: -x[0])
        picked: list[tuple[float, str]] = []
        for sc, s in scored:
            if all(overlap(s, p) < 0.8 for _, p in picked):
                picked.append((sc, s))
            if len(picked) == n:
                break
        return picked

    def _graph_chain(self, question: str, contexts: list[str]) -> str | None:
        """For knowledge-graph contexts: start at the entity the question names and follow the
        relations the question asks about (owned by -> led by -> reports to), like an LLM reading triples."""
        triples = []
        for c in contexts:
            if c.startswith("Knowledge graph facts"):
                for line in c.splitlines()[1:]:
                    m = re.match(r"(.+?) (is owned by|are owned by|are handled by|is led by|reports to) (.+)\.$", line)
                    if m:
                        triples.append(m.groups())
        if not triples:
            return None
        q = set(content_tokens(self._expand(question)))
        subjects = {s for s, _, _ in triples}
        seeds = sorted(subjects, key=lambda e: -len(q & set(content_tokens(e))))
        if not seeds or not q & set(content_tokens(seeds[0])):
            return None
        node, chain, seen = seeds[0], [], set()
        while node not in seen:
            seen.add(node)
            nxt = [t for t in triples if t[0] == node and set(content_tokens(t[1])) & q]
            if not nxt:
                break
            s_, p_, o_ = nxt[0]
            chain.append(f"{s_} {p_} {o_}.")
            node = o_
        return " ".join(chain) if len(chain) >= 2 else None

    # --- the one entry point
    def generate(self, task: str, prompt: str = "", **d) -> str:
        q = d.get("question", "")
        if task == "answer":
            chain = self._graph_chain(q, d.get("contexts", []))
            if chain:
                return chain
            best = self._best_sentences(q, d.get("contexts", []))
            if not best or best[0][0] < self.threshold:
                return prompts.IDK
            picked = [s for score, s in best if score >= self.threshold * 0.8]
            return " ".join(picked[:3])
        if task == "answer_direct":
            m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", q)
            if m:
                return f"{float(m.group(1)) * float(m.group(2)) / 100:g}"
            return "Hello! I can answer questions about Nordlys Bank's products, fees and policies."
        if task in ("rewrite", "hyde"):
            return self._expand(q)
        if task == "multi_query":
            exp = self._expand(q)
            keywords = " ".join(t for t in content_tokens(exp) if t in DOMAIN) or q
            return json.dumps([q, exp, keywords])
        if task == "grade":
            ct = set(content_tokens(d.get("context", "")))
            qt = {t for t in content_tokens(q) if t not in GENERIC}
            exp = {t for t in content_tokens(self._expand(q)) if t not in GENERIC} - qt
            covered = len(qt & ct) + (1 if exp & ct else 0)  # a synonym hit counts once
            return "yes" if qt and covered / len(qt) > 0.5 else "no"
        if task == "rerank":
            return json.dumps([round(10 * overlap(self._expand(q), p), 2) for p in d.get("passages", [])])
        if task == "decide_retrieval":
            return "yes" if set(content_tokens(self._expand(q))) & DOMAIN else "no"
        if task == "critique":
            ans = d.get("answer", "")
            if ans.strip() == prompts.IDK:
                return "supported"
            return "supported" if overlap(ans, " ".join(d.get("contexts", []))) >= 0.8 else "unsupported"
        if task == "route":
            toks = set(content_tokens(self._expand(q)))
            if not toks & DOMAIN:
                return "none"
            multi = (" and " in q.lower() and q.count("?") <= 1 and len(content_tokens(q)) > 6) or \
                    re.search(r"\b(who|whom).*(report|lead|head)|compare|difference|both|total|combined", q.lower())
            return "multi" if multi else "single"
        if task == "decompose":
            parts = [p.strip(" ?") + "?" for p in re.split(r"\band\b|,", q) if len(p.split()) > 2]
            return json.dumps(parts if len(parts) > 1 else [q, self._expand(q)])
        if task == "entities":
            ql = q.lower()
            found = [c for c in d.get("candidates", []) if c.lower() in ql or
                     any(w in ql for w in c.lower().split() if len(w) > 4 and w not in {"nordlys", "account", "savings"})]
            return json.dumps(found)
        raise ValueError(f"OfflineLLM has no rule for task {task!r}")

    def chat_tools(self, messages: list[dict], tools: list[dict], **d) -> dict:
        """Simple tool policy: search docs, then the graph if the docs did not answer, then answer."""
        q = d.get("question", "")
        used = [m.get("name") for m in messages if m.get("role") == "tool"]
        results = [m.get("content", "") for m in messages if m.get("role") == "tool"]
        tool_names = {t["function"]["name"] for t in tools}
        best = self._best_sentences(q, results)
        good = bool(best) and best[0][0] >= self.threshold
        multi = self.generate("route", question=q) == "multi"

        def call(name: str, args: dict) -> dict:
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"call_{len(used)}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}]}

        if "search_docs" not in used:
            return call("search_docs", {"query": self._expand(q)})
        if multi and "search_graph" in tool_names and "search_graph" not in used:
            return call("search_graph", {"question": q})
        if not good and "search_graph" in tool_names and "search_graph" not in used:
            return call("search_graph", {"question": q})
        return {"role": "assistant", "content": self.generate("answer", question=q, contexts=results)}

    def describe_image(self, path: Path) -> str:
        raise RuntimeError("Offline mode uses the stored captions in data/images/captions.json")


class CountingLLM:
    """Wraps an LLM and counts calls, so the evaluation can compare cost per pattern."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.name = inner.name

    def generate(self, task: str, prompt: str = "", **data) -> str:
        self.calls += 1
        from .tracing import span
        with span(f"llm.{task}", {"gen_ai.operation.name": "chat", "gen_ai.request.model": self.name, "rag.task": task}):
            return self.inner.generate(task, prompt, **data)

    def chat_tools(self, messages: list[dict], tools: list[dict], **data) -> dict:
        self.calls += 1
        from .tracing import span
        with span("llm.agent", {"gen_ai.operation.name": "chat", "gen_ai.request.model": self.name}):
            return self.inner.chat_tools(messages, tools, **data)

    def describe_image(self, path):
        self.calls += 1
        return self.inner.describe_image(path)
