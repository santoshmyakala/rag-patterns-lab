# Agentic RAG

Instead of a fixed pipeline, an LLM agent decides what to search, in which tool, how many times, and when it has enough to answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Agentic RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. The agent gets the question and two tools: search_docs (hybrid text search) and search_graph (graph walk).
2. It calls tools, reads the results and decides the next step.
3. Simple questions usually need one search; relationship questions add a graph lookup.
4. It answers when it has enough facts, or abstains after 4 steps.

## Strengths

- One design that handles simple and multi-hop questions
- Easy to extend with more tools (SQL, APIs, web)
- Every tool call is visible in traces

## Trade-offs

- Least predictable cost and latency
- Needs a model that is good at tool calling
- Harder to test: needs step limits, guardrails and good tracing

## Use it when

Questions vary a lot and need different sources, and you can monitor agent behaviour.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern agentic` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Agentic RAG** | 71% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 0/2 | 0/1 | 1/2 | 2.6 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "Who does the leader of the team that handles unauthorised transaction refunds report to?" --pattern agentic --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_agentic_rag.py`](../../tests/test_agentic_rag.py)
