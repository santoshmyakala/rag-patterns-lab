# Self-RAG

The model reflects at every step: does this question need documents, are these chunks relevant, is my answer actually supported? If not, it retrieves more and tries again, or abstains.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Self-RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Reflect: does the question need retrieval at all? If not, answer directly.
2. Retrieve and grade each chunk for relevance.
3. Draft an answer from the relevant chunks.
4. Critique: is every claim supported by the chunks? If yes, return it.
5. If not, retrieve twice as many chunks and try again; after the last try, abstain.

## Strengths

- Skips retrieval for small talk and arithmetic
- Checks its own answer for unsupported claims
- Abstains instead of hallucinating

## Trade-offs

- Many LLM calls per question; latency varies with retries
- The original Self-RAG trains reflection tokens into the model; this version uses prompts, which depend on how good the model is at judging itself

## Use it when

You need grounded answers and a guard against hallucination, and can trade latency for it.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern self_rag` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Self-RAG** | 71% | 82% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 1/1 | 2/2 | 7.9 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "What is 15% of 2000?" --pattern self_rag --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_self_rag.py`](../../tests/test_self_rag.py)
