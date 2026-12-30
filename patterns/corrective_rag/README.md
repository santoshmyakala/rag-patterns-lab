# Corrective RAG

Never trust retrieval blindly. Corrective RAG (CRAG) grades every retrieved chunk, and when the results are weak it corrects course: rewrite the query and search again, or abstain.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Corrective RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Retrieve the top-4 chunks.
2. The LLM grades each chunk as relevant or not.
3. Correct (2+ relevant): answer from the relevant chunks only.
4. Ambiguous (1 relevant) or incorrect (none): rewrite the query and run a corrective search, then grade again. The original paper uses web search here; this repo uses a keyword search, with a hook to plug in web search.
5. Still nothing relevant: answer 'I don't know' instead of guessing.

## Strengths

- Stops irrelevant chunks from reaching the answer
- Says 'I don't know' for questions outside the documents
- The relevant / ambiguous / incorrect state is easy to monitor in production

## Trade-offs

- One grading call per chunk: the most expensive pattern here
- A strict grader can throw away useful chunks

## Use it when

A wrong answer is worse than no answer: banking, health, legal, internal policy.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern corrective` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Corrective RAG** | 64% | 82% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 2/2 | 7.7 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "Does Nordlys Bank offer pet insurance?" --pattern corrective --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_corrective_rag.py`](../../tests/test_corrective_rag.py)
