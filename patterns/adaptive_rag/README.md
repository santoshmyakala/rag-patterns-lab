# Adaptive RAG

Not every question deserves the same pipeline. A router classifies each question and sends it to the cheapest strategy that can answer it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Adaptive RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. The LLM router classifies the question as none, single or multi.
2. none: answer directly, no retrieval.
3. single: one hybrid retrieval step, then answer.
4. multi: decompose into sub-questions and retrieve iteratively, feeding each hop's answer into the next query.
5. Combine everything into the final answer.

## Strengths

- Spends money only where questions need it
- Handles multi-part questions with decomposition
- One place to add new routes later (SQL, web search, tools)

## Trade-offs

- A wrong route gives a wrong answer: the router needs its own evaluation
- Iterative text retrieval can still miss long chains that a graph connects directly

## Use it when

Traffic is mixed: many simple questions, some complex ones, and cost or latency matters.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern adaptive` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Adaptive RAG** | 64% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 1/1 | 1/2 | 2.6 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "What is the Fixed 12 interest rate and what is the minimum deposit for Fixed 12?" --pattern adaptive --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_adaptive_rag.py`](../../tests/test_adaptive_rag.py)
