# HyDE RAG

Short questions and long documents look different in embedding space. HyDE asks the LLM to write a hypothetical answer passage first, and searches with that passage, which looks like the documents.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="HyDE RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. The LLM writes a short passage that would answer the question (facts may be invented).
2. Embed the passage, blended with a little of the question vector so search does not drift.
3. Vector search with that embedding.
4. Answer from the real retrieved chunks, never from the hypothetical passage.

## Strengths

- Improves recall for short or vague questions with no training data
- Works with any embedding model
- Only one extra LLM call

## Trade-offs

- If the LLM's guess points the wrong way, retrieval follows it
- Adds latency before retrieval can even start
- Little gain when questions already use the documents' wording

## Use it when

Questions are short and phrased very differently from the documents, for example customers asking about technical manuals.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern hyde` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **HyDE RAG** | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 2.0 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "How much does a SWIFT transfer cost?" --pattern hyde --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_hyde_rag.py`](../../tests/test_hyde_rag.py)
