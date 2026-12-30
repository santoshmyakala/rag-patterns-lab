"""Writes patterns/<pattern>/README.md from the text below plus fresh offline evaluation numbers.

    python scripts/pattern_docs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from patterns import all_patterns  # noqa: E402
from rag_core import evaluate  # noqa: E402
from rag_core.embeddings import HashingEmbedder  # noqa: E402
from rag_core.kb import KnowledgeBase  # noqa: E402
from rag_core.llm import OfflineLLM  # noqa: E402

DOCS = {
    "naive": dict(
        pkg="naive_rag",
        idea="The baseline every other pattern is measured against: embed the question, take the most similar chunks, "
             "and let the LLM answer from them. One retrieval, one LLM call.",
        steps=["Index time: split documents into chunks by section and embed them into a vector index.",
               "Embed the question with the same model.",
               "Take the top-k chunks by cosine similarity.",
               "Ask the LLM to answer only from those chunks, or say it does not know."],
        good=["Cheapest and fastest: one embedding and one LLM call", "Easy to build, debug and explain",
              "Good enough for direct questions whose answer sits in one chunk"],
        bad=["Misses exact terms that embeddings blur (product codes, IDs, rare names)",
             "Cannot connect facts that live in different documents",
             "Always retrieves, even for questions that need no documents",
             "Uses whatever comes back, relevant or not"],
        when="You need a first version quickly, questions are simple and the documents are clean."),
    "advanced": dict(
        pkg="advanced_rag",
        idea="Keeps the naive pipeline but improves both ends of it: a better query going in, and a cleaner context "
             "coming out.",
        steps=["Pre-retrieval: the LLM rewrites the question into a precise search query and writes several alternative queries.",
               "Retrieval: run a vector search for every query and merge the result lists with Reciprocal Rank Fusion.",
               "Post-retrieval: the LLM scores each candidate chunk (reranking) and only the best three are kept.",
               "Generate the answer from the reranked chunks."],
        good=["Handles vague or badly phrased questions", "Multi-query raises recall; reranking raises precision",
              "Smaller, cleaner context means fewer distractions for the LLM"],
        bad=["Four LLM calls instead of one: more cost and latency",
             "Still single-shot: no multi-hop reasoning, no abstain logic",
             "In production, a cross-encoder reranker is usually cheaper than an LLM reranker"],
        when="Users ask in their own words and recall matters, and you can afford a few extra LLM calls."),
    "hybrid": dict(
        pkg="hybrid_rag",
        idea="Runs keyword search (BM25) and vector search side by side and fuses the two rankings. Keywords catch exact "
             "terms; vectors catch meaning.",
        steps=["Index time: build a BM25 keyword index and a vector index over the same chunks.",
               "Search both with the question (top-8 each).",
               "Merge the lists with Reciprocal Rank Fusion: each chunk scores 1 / (60 + rank) per list.",
               "Answer from the fused top-4."],
        good=["Finds exact product codes, numbers, error codes and names that embeddings miss",
              "No extra LLM calls: same cost as naive RAG", "RRF needs no score tuning between the two retrievers"],
        bad=["Two indexes to build and keep in sync", "Does not fix multi-hop or abstain problems"],
        when="Documents are full of identifiers (product codes, SKUs, ticket numbers, legal references). Usually the best "
             "default for production search."),
    "hyde": dict(
        pkg="hyde_rag",
        idea="Short questions and long documents look different in embedding space. HyDE asks the LLM to write a "
             "hypothetical answer passage first, and searches with that passage, which looks like the documents.",
        steps=["The LLM writes a short passage that would answer the question (facts may be invented).",
               "Embed the passage, blended with a little of the question vector so search does not drift.",
               "Vector search with that embedding.",
               "Answer from the real retrieved chunks, never from the hypothetical passage."],
        good=["Improves recall for short or vague questions with no training data",
              "Works with any embedding model", "Only one extra LLM call"],
        bad=["If the LLM's guess points the wrong way, retrieval follows it",
             "Adds latency before retrieval can even start",
             "Little gain when questions already use the documents' wording"],
        when="Questions are short and phrased very differently from the documents, for example customers asking about "
             "technical manuals."),
    "corrective": dict(
        pkg="corrective_rag",
        idea="Never trust retrieval blindly. Corrective RAG (CRAG) grades every retrieved chunk, and when the results are "
             "weak it corrects course: rewrite the query and search again, or abstain.",
        steps=["Retrieve the top-4 chunks.",
               "The LLM grades each chunk as relevant or not.",
               "Correct (2+ relevant): answer from the relevant chunks only.",
               "Ambiguous (1 relevant) or incorrect (none): rewrite the query and run a corrective search, then grade again. "
               "The original paper uses web search here; this repo uses a keyword search, with a hook to plug in web search.",
               "Still nothing relevant: answer 'I don't know' instead of guessing."],
        good=["Stops irrelevant chunks from reaching the answer", "Says 'I don't know' for questions outside the documents",
              "The relevant / ambiguous / incorrect state is easy to monitor in production"],
        bad=["One grading call per chunk: the most expensive pattern here",
             "A strict grader can throw away useful chunks"],
        when="A wrong answer is worse than no answer: banking, health, legal, internal policy."),
    "self_rag": dict(
        pkg="self_rag",
        idea="The model reflects at every step: does this question need documents, are these chunks relevant, is my "
             "answer actually supported? If not, it retrieves more and tries again, or abstains.",
        steps=["Reflect: does the question need retrieval at all? If not, answer directly.",
               "Retrieve and grade each chunk for relevance.",
               "Draft an answer from the relevant chunks.",
               "Critique: is every claim supported by the chunks? If yes, return it.",
               "If not, retrieve twice as many chunks and try again; after the last try, abstain."],
        good=["Skips retrieval for small talk and arithmetic", "Checks its own answer for unsupported claims",
              "Abstains instead of hallucinating"],
        bad=["Many LLM calls per question; latency varies with retries",
             "The original Self-RAG trains reflection tokens into the model; this version uses prompts, which depend on how "
             "good the model is at judging itself"],
        when="You need grounded answers and a guard against hallucination, and can trade latency for it."),
    "adaptive": dict(
        pkg="adaptive_rag",
        idea="Not every question deserves the same pipeline. A router classifies each question and sends it to the "
             "cheapest strategy that can answer it.",
        steps=["The LLM router classifies the question as none, single or multi.",
               "none: answer directly, no retrieval.",
               "single: one hybrid retrieval step, then answer.",
               "multi: decompose into sub-questions and retrieve iteratively, feeding each hop's answer into the next query.",
               "Combine everything into the final answer."],
        good=["Spends money only where questions need it", "Handles multi-part questions with decomposition",
              "One place to add new routes later (SQL, web search, tools)"],
        bad=["A wrong route gives a wrong answer: the router needs its own evaluation",
             "Iterative text retrieval can still miss long chains that a graph connects directly"],
        when="Traffic is mixed: many simple questions, some complex ones, and cost or latency matters."),
    "graph": dict(
        pkg="graph_rag",
        idea="Some answers are a chain of facts spread over several documents: product, owning team, team lead, manager. "
             "Graph RAG stores those facts as a knowledge graph and walks the relations, so the whole chain arrives together.",
        steps=["Index time: the LLM extracts (subject, relation, object) triples from every chunk into a knowledge graph "
               "(a curated graph ships in data/graph.json; rag_core.graph.extract_graph rebuilds it with an LLM).",
               "The LLM links the question to entities in the graph.",
               "Walk up to 3 hops from those entities and collect the connected facts.",
               "Add the top-2 text chunks for detail.",
               "Answer from the facts and the text."],
        good=["Answers multi-hop questions that similarity search cannot", "Facts come with explicit relations, easy to explain",
              "Works well for organisations, products, dependencies, regulations"],
        bad=["Building and updating the graph costs LLM calls at index time",
             "Extraction errors become wrong facts", "Weak on details that are not entities or relations"],
        when="Questions follow relationships: who owns what, what depends on what, who reports to whom."),
    "agentic": dict(
        pkg="agentic_rag",
        idea="Instead of a fixed pipeline, an LLM agent decides what to search, in which tool, how many times, and when it "
             "has enough to answer.",
        steps=["The agent gets the question and two tools: search_docs (hybrid text search) and search_graph (graph walk).",
               "It calls tools, reads the results and decides the next step.",
               "Simple questions usually need one search; relationship questions add a graph lookup.",
               "It answers when it has enough facts, or abstains after 4 steps."],
        good=["One design that handles simple and multi-hop questions", "Easy to extend with more tools (SQL, APIs, web)",
              "Every tool call is visible in traces"],
        bad=["Least predictable cost and latency", "Needs a model that is good at tool calling",
             "Harder to test: needs step limits, guardrails and good tracing"],
        when="Questions vary a lot and need different sources, and you can monitor agent behaviour."),
    "multimodal": dict(
        pkg="multimodal_rag",
        idea="Some facts exist only in charts, screenshots or scanned tables. Multimodal RAG makes images searchable next to "
             "text, so those facts can be found.",
        steps=["Index time: a vision model captions every image, including its title, every label and value, and the trend. "
               "Offline, the stored captions in data/images/captions.json are used.",
               "Embed the captions into the same index as text and table chunks; build a keyword index over all of them.",
               "Hybrid search over the combined index.",
               "Answer from text, tables and image captions; image hits are reported as sources."],
        good=["Answers questions whose facts live only in charts or images",
              "Caption-then-embed works with any text embedding model",
              "Captions are readable and can be reviewed"],
        bad=["Captioning costs one vision call per image at index time",
             "Small values can be misread; captions need spot checks",
             "The alternative, multimodal embeddings (such as CLIP), needs an image-capable embedding model"],
        when="Reports, dashboards, slide decks or scanned documents carry key numbers in images."),
}

TYPES = evaluate.TYPES


def main():
    pats = all_patterns()
    kb = KnowledgeBase.build(HashingEmbedder())
    llm = OfflineLLM()
    scores = {s.pattern: s for s in evaluate.run(pats, kb, llm, evaluate.load_questions())}
    naive = scores["naive"]
    for name, d in DOCS.items():
        cls, s = pats[name], scores[name]
        head = ["Accuracy", "Source recall", *[t for _, t in TYPES], "LLM calls / q"]
        row = [f"{s.accuracy:.0%}", f"{s.recall:.0%}", *[s.by_type(t) for t, _ in TYPES], f"{s.calls:.1f}"]
        base = [f"{naive.accuracy:.0%}", f"{naive.recall:.0%}", *[naive.by_type(t) for t, _ in TYPES], f"{naive.calls:.1f}"]
        table = ["| | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 1), f"| **{cls.title}** | " + " | ".join(row) + " |"]
        if name != "naive":
            table.append("| Naive RAG (baseline) | " + " | ".join(base) + " |")
        md = f"""# {cls.title}

{d['idea']}

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="{cls.title} architecture" src="architecture-light.svg">
</picture>

## How it works

{chr(10).join(f"{i}. {step}" for i, step in enumerate(d['steps'], 1))}

## Strengths

{chr(10).join(f"- {g}" for g in d['good'])}

## Trade-offs

{chr(10).join(f"- {b}" for b in d['bad'])}

## Use it when

{d['when']}

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern {name}` for real-model numbers.

{chr(10).join(table)}

## Try it

```bash
python -m rag_core ask "{_example(name)}" --pattern {name} --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_{d['pkg']}.py`](../../tests/test_{d['pkg']}.py)
"""
        (ROOT / "patterns" / d["pkg"] / "README.md").write_text(md, encoding="utf-8")
    print("pattern READMEs written")


def _example(name: str) -> str:
    return {
        "naive": "What is the interest rate on Flex Savings?",
        "advanced": "I lost my card, what should I do?",
        "hybrid": "What is the annual fee for NB-GOLD-495?",
        "hyde": "How much does a SWIFT transfer cost?",
        "corrective": "Does Nordlys Bank offer pet insurance?",
        "self_rag": "What is 15% of 2000?",
        "adaptive": "What is the Fixed 12 interest rate and what is the minimum deposit for Fixed 12?",
        "graph": "Who is the manager of the person who leads the team that owns Nordlys Gold?",
        "agentic": "Who does the leader of the team that handles unauthorised transaction refunds report to?",
        "multimodal": "What was the Flex Savings interest rate in Q1 2025?",
    }[name]


if __name__ == "__main__":
    main()
