"""Draws every architecture diagram (light + dark) from the specs below.

    python scripts/diagrams.py

Writes patterns/<pattern>/architecture-{light,dark}.svg and docs/overview-{light,dark}.svg.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT = "-apple-system,Segoe UI,Helvetica,Arial,sans-serif"

THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", line="#8c959f", frame="#d1d9e0",
                  kinds={"io": ("#f6f8fa", "#8c959f"), "llm": ("#fbefff", "#8250df"), "retrieve": ("#ddf4ff", "#0969da"),
                         "index": ("#dafbe1", "#1a7f37"), "decide": ("#fff1e5", "#bc4c00"), "out": ("#d8f3f0", "#0f766e"),
                         "stop": ("#ffebe9", "#cf222e")}),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#9198a1", line="#6e7681", frame="#3d444d",
                 kinds={"io": ("#151b23", "#6e7681"), "llm": ("#2a1a45", "#ab7df8"), "retrieve": ("#0f2a4a", "#4493f8"),
                        "index": ("#12301b", "#3fb950"), "decide": ("#3a2010", "#f0883e"), "out": ("#0d3330", "#2dd4bf"),
                        "stop": ("#3c1618", "#f85149")}),
}
LEGEND = [("io", "input / output"), ("llm", "LLM call"), ("retrieve", "retrieval"), ("index", "index / store"),
          ("decide", "decision"), ("stop", "abstain")]

CW, RH, BW, BH, PAD = 200, 120, 160, 64, 40

# node: id -> (col, row, label, sub, kind);  edge: (from, to, label, style) style: solid | dashed | below
SPECS: dict[str, dict] = {
    "naive_rag": dict(title="Naive RAG", nodes={
        "q": (0, 0, "Question", "", "io"), "e": (1, 0, "Embed", "question", "retrieve"),
        "s": (2, 0, "Vector search", "top-k chunks", "retrieve"), "g": (3, 0, "LLM", "answer from chunks", "llm"),
        "a": (4, 0, "Answer", "+ sources", "out"),
        "d": (0, 1, "Documents", "markdown + tables", "io"), "c": (1, 1, "Chunk + embed", "by section", "index"),
        "v": (2, 1, "Vector index", "cosine", "index")},
        edges=[("q", "e"), ("e", "s"), ("s", "g"), ("g", "a"), ("d", "c"), ("c", "v"), ("v", "s", "", "dashed")]),
    "advanced_rag": dict(title="Advanced RAG", groups=[("pre-retrieval", 1, 0, 2, 0), ("post-retrieval", 3, 1, 4, 1)], nodes={
        "q": (0, 0, "Question", "", "io"), "r": (1, 0, "LLM rewrite", "precise query", "llm"),
        "m": (2, 0, "LLM multi-query", "3 variants", "llm"), "s": (3, 0, "Vector search", "per query", "retrieve"),
        "f": (4, 0, "RRF fusion", "8 candidates", "retrieve"), "rr": (4, 1, "LLM rerank", "score 0-10", "llm"),
        "t": (3, 1, "Keep top-3", "best chunks", "retrieve"), "g": (2, 1, "LLM", "answer", "llm"), "a": (1, 1, "Answer", "", "out")},
        edges=[("q", "r"), ("r", "m"), ("m", "s", "x3"), ("s", "f"), ("f", "rr"), ("rr", "t"), ("t", "g"), ("g", "a")]),
    "hybrid_rag": dict(title="Hybrid RAG", nodes={
        "q": (0, 0.5, "Question", "", "io"), "b": (1, 0, "BM25", "exact keywords", "retrieve"),
        "v": (1, 1, "Vector search", "meaning", "retrieve"), "f": (2, 0.5, "RRF fusion", "1 / (60 + rank)", "retrieve"),
        "g": (3, 0.5, "LLM", "answer", "llm"), "a": (4, 0.5, "Answer", "", "out")},
        edges=[("q", "b"), ("q", "v"), ("b", "f"), ("v", "f"), ("f", "g"), ("g", "a")]),
    "hyde_rag": dict(title="HyDE RAG", nodes={
        "q": (0, 0, "Question", "", "io"), "h": (1, 0, "LLM", "hypothetical doc", "llm"),
        "e": (2, 0, "Embed passage", "+ 30% question", "retrieve"), "s": (3, 0, "Vector search", "real chunks", "retrieve"),
        "g": (4, 0, "LLM", "answer", "llm"), "a": (5, 0, "Answer", "", "out")},
        edges=[("q", "h"), ("h", "e"), ("e", "s"), ("s", "g"), ("g", "a"), ("q", "g", "original question", "below")]),
    "corrective_rag": dict(title="Corrective RAG", nodes={
        "q": (0, 0, "Question", "", "io"), "r": (1, 0, "Vector search", "top-4", "retrieve"),
        "gr": (2, 0, "LLM grade", "each chunk", "llm"), "d": (3, 0, "Relevant?", "correct / ambiguous / incorrect", "decide"),
        "g": (4, 0, "LLM", "answer from graded", "llm"), "a": (5, 0, "Answer", "", "out"),
        "rw": (3, 1, "LLM rewrite", "query", "llm"), "cs": (4, 1, "Corrective search", "BM25 / web search", "retrieve"),
        "x": (5, 1, "Abstain", "nothing relevant", "stop")},
        edges=[("q", "r"), ("r", "gr"), ("gr", "d"), ("d", "g", "correct"), ("g", "a"),
               ("d", "rw", "weak"), ("rw", "cs"), ("cs", "g", "graded"), ("cs", "x", "", "dashed")]),
    "self_rag": dict(title="Self-RAG", nodes={
        "q": (0, 0, "Question", "", "io"), "n": (1, 0, "Retrieve?", "LLM reflects", "decide"),
        "dir": (1, 1, "LLM", "answer directly", "llm"), "r": (2, 0, "Vector search", "top-k", "retrieve"),
        "rel": (3, 0, "LLM: relevant?", "grade chunks", "llm"), "g": (4, 0, "LLM draft", "from relevant", "llm"),
        "sup": (5, 0, "Supported?", "LLM critique", "decide"), "a": (6, 0, "Answer", "", "out"),
        "x": (5, 1, "Abstain", "after retries", "stop")},
        edges=[("q", "n"), ("n", "dir", "no"), ("n", "r", "yes"), ("r", "rel"), ("rel", "g"), ("g", "sup"), ("sup", "a", "yes"),
               ("sup", "r", "no: retry with 2k", "below"), ("sup", "x", "", "dashed")]),
    "adaptive_rag": dict(title="Adaptive RAG", nodes={
        "q": (0, 1, "Question", "", "io"), "c": (1, 1, "LLM router", "classify", "decide"),
        "n": (2, 0, "No retrieval", "answer directly", "llm"), "s": (2, 1, "Hybrid search", "one step", "retrieve"),
        "dc": (2, 2, "LLM decompose", "sub-questions", "llm"), "it": (3, 2, "Iterative hops", "answer feeds next query", "retrieve"),
        "g": (3, 1, "LLM", "answer", "llm"), "a": (4, 1, "Answer", "", "out")},
        edges=[("q", "c"), ("c", "n", "none"), ("c", "s", "single"), ("c", "dc", "multi"), ("dc", "it"), ("s", "g"),
               ("it", "g"), ("g", "a"), ("n", "a", "", "dashed")]),
    "graph_rag": dict(title="Graph RAG", groups=[("index time", 0, 1, 2, 1)], nodes={
        "q": (0, 0, "Question", "", "io"), "el": (1, 0, "LLM entity linking", "names in graph", "llm"),
        "w": (2, 0, "Graph walk", "3 hops", "retrieve"), "t": (3, 0, "+ text chunks", "top-2 vector", "retrieve"),
        "g": (4, 0, "LLM", "answer from facts", "llm"), "a": (5, 0, "Answer", "", "out"),
        "d": (0, 1, "Documents", "", "io"), "x": (1, 1, "LLM extract", "(s, relation, o)", "llm"),
        "kg": (2, 1, "Knowledge graph", "entities + relations", "index")},
        edges=[("q", "el"), ("el", "w"), ("w", "t"), ("t", "g"), ("g", "a"), ("d", "x"), ("x", "kg"), ("kg", "w", "", "dashed")]),
    "agentic_rag": dict(title="Agentic RAG", nodes={
        "q": (0, 1, "Question", "", "io"), "ag": (1, 1, "LLM agent", "plans, calls tools", "llm"),
        "sd": (2, 0, "search_docs", "hybrid text search", "retrieve"), "sg": (2, 2, "search_graph", "graph walk", "retrieve"),
        "ix": (3, 0, "Text indexes", "BM25 + vectors", "index"), "kg": (3, 2, "Knowledge graph", "", "index"),
        "a": (3, 1, "Answer", "when enough facts", "out")},
        edges=[("q", "ag"), ("ag", "sd", "tool call"), ("ag", "sg", "tool call"), ("sd", "ix", "", "dashed"),
               ("sg", "kg", "", "dashed"), ("ag", "a", "done (max 4 steps)")]),
    "multimodal_rag": dict(title="Multimodal RAG", groups=[("index time", 0, 0, 2, 1)], nodes={
        "t": (0, 0, "Text + tables", "markdown docs", "io"), "i": (0, 1, "Images + charts", "PNG", "io"),
        "c": (1, 0, "Chunk", "text, tables", "index"), "v": (1, 1, "Vision LLM", "caption every value", "llm"),
        "mi": (2, 0.5, "One index", "text + captions", "index"), "q": (3, 1.5, "Question", "", "io"),
        "s": (3, 0.5, "Hybrid search", "all modalities", "retrieve"), "g": (4, 0.5, "LLM", "answer", "llm"),
        "a": (5, 0.5, "Answer", "+ image source", "out")},
        edges=[("t", "c"), ("i", "v"), ("c", "mi"), ("v", "mi"), ("mi", "s", "", "dashed"), ("q", "s"), ("s", "g"), ("g", "a")]),
}

OVERVIEW = dict(title="rag-patterns-lab: one corpus, one core, ten architectures, one evaluation",
    groups=[("10 patterns, each in its own folder", 2, 0, 3, 3)], nodes={
    "d": (0, 1.5, "Shared corpus", "docs, tables, charts", "io"), "core": (1, 1.5, "rag_core", "indexes, LLM, graph", "index"),
    **{f"p{i}": (2 + (i // 5), i % 5 * 0.75, name, "", kind) for i, (name, kind) in enumerate([
        ("Naive", "retrieve"), ("Advanced", "retrieve"), ("Hybrid", "retrieve"), ("HyDE", "retrieve"), ("Corrective", "decide"),
        ("Self-RAG", "decide"), ("Adaptive", "decide"), ("Graph", "index"), ("Agentic", "llm"), ("Multimodal", "llm")])},
    "ev": (4, 1.5, "Evaluation", "same 14 questions", "out")},
    edges=[("d", "core"), ("core", "@0"), ("@0", "ev")])


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(spec: dict, t: dict, short_boxes: bool = False) -> str:
    nodes = spec["nodes"]
    cols = max(n[0] for n in nodes.values()) + 1
    rows = max(n[1] for n in nodes.values()) + 1
    bh = 44 if short_boxes else BH
    top = 70
    W = int(PAD * 2 + (cols - 1) * CW + BW)
    H = int(top + (rows - 1) * RH + bh + 110)

    def box(nid):
        c, r = nodes[nid][0], nodes[nid][1]
        x, y = PAD + c * CW, top + r * RH
        return x, y, x + BW, y + bh

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="{esc(spec["title"])} architecture">',
           f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
           f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{t["line"]}"/></marker></defs>',
           f'<text x="{PAD}" y="38" font-family="{FONT}" font-size="20" font-weight="700" fill="{t["fg"]}">{esc(spec["title"])}</text>']

    for label, c0, r0, c1, r1 in spec.get("groups", []):
        x0, y0 = PAD + c0 * CW - 14, top + r0 * RH - 22
        x1, y1 = PAD + c1 * CW + BW + 14, top + r1 * RH + bh + 12
        out.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="12" fill="none" stroke="{t["frame"]}" stroke-dasharray="6 5"/>')
        out.append(f'<text x="{x0 + 10}" y="{y0 + 15}" font-family="{FONT}" font-size="11" font-weight="600" fill="{t["muted"]}">{esc(label.upper())}</text>')

    def gbox(i):
        _, c0, r0, c1, r1 = spec["groups"][i]
        return PAD + c0 * CW - 14, top + r0 * RH - 22, PAD + c1 * CW + BW + 14, top + r1 * RH + bh + 12

    for e in spec["edges"]:
        a, b = e[0], e[1]
        label = e[2] if len(e) > 2 else ""
        style = e[3] if len(e) > 3 else "solid"
        ax0, ay0, ax1, ay1 = gbox(int(a[1:])) if a.startswith("@") else box(a)
        bx0, by0, bx1, by1 = gbox(int(b[1:])) if b.startswith("@") else box(b)
        acx, acy, bcx, bcy = (ax0 + ax1) / 2, (ay0 + ay1) / 2, (bx0 + bx1) / 2, (by0 + by1) / 2
        dash = ' stroke-dasharray="5 4"' if style in ("dashed",) else ""
        if a.startswith("@") or b.startswith("@"):
            y = bcy if a.startswith("@") else acy  # run straight across at the plain node's height
            d = f"M{ax1},{y} L{bx0 - 2},{y}"
            lx, ly = 0, 0
        elif style == "below":
            yb = max(ay1, by1) + 34
            d = f"M{acx},{ay1} L{acx},{yb} L{bcx},{yb} L{bcx},{by1 + 2}"
            lx, ly = (acx + bcx) / 2, yb - 6
            dash = ' stroke-dasharray="5 4"'
        elif style == "fan":
            d = f"M{ax1},{acy} C{(ax1 + bx0) / 2},{acy} {(ax1 + bx0) / 2},{bcy} {bx0 - 2},{bcy}"
            lx, ly = 0, 0
        elif abs(acy - bcy) < 1:
            x1, x2 = (ax1, bx0 - 2) if bcx > acx else (ax0, bx1 + 2)
            d = f"M{x1},{acy} L{x2},{bcy}"
            lx, ly = (x1 + x2) / 2, acy - 8
        elif abs(acx - bcx) < 1:
            y1, y2 = (ay1, by0 - 2) if bcy > acy else (ay0, by1 + 2)
            d = f"M{acx},{y1} L{bcx},{y2}"
            lx, ly = acx + 8, (y1 + y2) / 2
        else:
            # leave sideways, then turn into the target from above/below
            x1 = ax1 if bcx > acx else ax0
            y2 = by0 - 2 if bcy > acy else by1 + 2
            if abs(bcx - acx) <= CW + 1:
                xm = (ax1 + bx0) / 2 if bcx > acx else (ax0 + bx1) / 2
                d = f"M{x1},{acy} L{xm},{acy} L{xm},{bcy} L{bx0 - 2 if bcx > acx else bx1 + 2},{bcy}"
                lx, ly = xm + 6, (acy + bcy) / 2
            else:
                d = f"M{x1},{acy} L{bcx},{acy} L{bcx},{y2}"
                lx, ly = (x1 + bcx) / 2, acy - 8
        out.append(f'<path d="{d}" fill="none" stroke="{t["line"]}" stroke-width="1.6" marker-end="url(#ar)"{dash}/>')
        if label:
            anchor = "start" if (abs(acx - bcx) < 1 or (style == "solid" and abs(acx - bcx) <= CW + 1 and abs(acy - bcy) >= 1)) else "middle"
            out.append(f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-family="{FONT}" font-size="11" fill="{t["muted"]}">{esc(label)}</text>')

    for nid, (c, r, label, sub, kind) in nodes.items():
        x0, y0, x1, y1 = box(nid)
        fill, stroke = t["kinds"][kind]
        out.append(f'<rect x="{x0}" y="{y0}" width="{BW}" height="{bh}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        cy = (y0 + y1) / 2
        if sub:
            out.append(f'<text x="{(x0 + x1) / 2}" y="{cy - 3}" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="600" fill="{t["fg"]}">{esc(label)}</text>')
            out.append(f'<text x="{(x0 + x1) / 2}" y="{cy + 15}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{t["muted"]}">{esc(sub)}</text>')
        else:
            out.append(f'<text x="{(x0 + x1) / 2}" y="{cy + 5}" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="600" fill="{t["fg"]}">{esc(label)}</text>')

    lx = PAD
    for kind, label in LEGEND:
        fill, stroke = t["kinds"][kind]
        out.append(f'<rect x="{lx}" y="{H - 34}" width="14" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        out.append(f'<text x="{lx + 20}" y="{H - 22}" font-family="{FONT}" font-size="11.5" fill="{t["muted"]}">{esc(label)}</text>')
        lx += 20 + 7 * len(label) + 22
    out.append("</svg>")
    return "\n".join(out)


def main():
    for pkg, spec in SPECS.items():
        folder = ROOT / "patterns" / pkg
        folder.mkdir(parents=True, exist_ok=True)
        for name, theme in THEMES.items():
            (folder / f"architecture-{name}.svg").write_text(render(spec, theme), encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        (ROOT / "docs" / f"overview-{name}.svg").write_text(render(OVERVIEW, theme, short_boxes=True), encoding="utf-8")
    print("diagrams written")


if __name__ == "__main__":
    main()
