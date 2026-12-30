"""Command line.

  python -m rag_core list
  python -m rag_core ask "What is the Flex Savings rate?" --pattern hybrid
  python -m rag_core ask "Who does Maria Lind report to?" --pattern all
  python -m rag_core eval [--pattern graph] [--out results/offline.md] [--json results/offline.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config, evaluate, tracing


def _patterns(name: str) -> dict:
    from patterns import all_patterns
    pats = all_patterns()
    if name == "all":
        return pats
    if name not in pats:
        sys.exit(f"Unknown pattern {name!r}. Choose from: {', '.join(pats)} or all")
    return {name: pats[name]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_core", description="Compare RAG patterns on one corpus")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the patterns")
    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    a.add_argument("--pattern", default="naive")
    a.add_argument("--steps", action="store_true", help="show the pipeline steps")
    e = sub.add_parser("eval", help="run the evaluation set")
    e.add_argument("--pattern", default="all")
    e.add_argument("--out", type=Path)
    e.add_argument("--json", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for name, cls in _patterns("all").items():
            print(f"{name:<11} {cls.title:<16} {cls.summary}")
        return 0

    llm = config.build_llm()
    kb = config.build_kb(llm)
    label = f"{config.mode()} (llm={llm.name}, embeddings={kb.embedder.name})"

    if args.cmd == "ask":
        for name, cls in _patterns(args.pattern).items():
            r = cls(kb, llm).run(args.question)
            print(f"\n[{cls.title}] {r.answer}")
            print(f"  sources: {', '.join(r.sources) or '-'} | llm calls: {r.llm_calls} | {r.latency_ms:.0f} ms")
            if args.steps or args.pattern == "all":
                for s in r.steps:
                    print(f"    - {s}")
        tracing.flush()
        return 0

    scores = evaluate.run(_patterns(args.pattern), kb, llm, evaluate.load_questions())
    table = evaluate.markdown(scores, label)
    print(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        stable = {s.pattern: [{k: v for k, v in r.items() if k != "latency_ms"} for r in s.rows] for s in scores}
        args.json.write_text(json.dumps(stable, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tracing.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
