# Advanced RAG

Keeps the naive pipeline but improves both ends of it: a better query going in, and a cleaner context coming out.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Advanced RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Pre-retrieval: the LLM rewrites the question into a precise search query and writes several alternative queries.
2. Retrieval: run a vector search for every query and merge the result lists with Reciprocal Rank Fusion.
3. Post-retrieval: the LLM scores each candidate chunk (reranking) and only the best three are kept.
4. Generate the answer from the reranked chunks.

## Strengths

- Handles vague or badly phrased questions
- Multi-query raises recall; reranking raises precision
- Smaller, cleaner context means fewer distractions for the LLM

## Trade-offs

- Four LLM calls instead of one: more cost and latency
- Still single-shot: no multi-hop reasoning, no abstain logic
- In production, a cross-encoder reranker is usually cheaper than an LLM reranker

## Use it when

Users ask in their own words and recall matters, and you can afford a few extra LLM calls.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern advanced` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Advanced RAG** | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 4.0 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "I lost my card, what should I do?" --pattern advanced --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_advanced_rag.py`](../../tests/test_advanced_rag.py)
