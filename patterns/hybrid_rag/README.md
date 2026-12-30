# Hybrid RAG

Runs keyword search (BM25) and vector search side by side and fuses the two rankings. Keywords catch exact terms; vectors catch meaning.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Hybrid RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Index time: build a BM25 keyword index and a vector index over the same chunks.
2. Search both with the question (top-8 each).
3. Merge the lists with Reciprocal Rank Fusion: each chunk scores 1 / (60 + rank) per list.
4. Answer from the fused top-4.

## Strengths

- Finds exact product codes, numbers, error codes and names that embeddings miss
- No extra LLM calls: same cost as naive RAG
- RRF needs no score tuning between the two retrievers

## Trade-offs

- Two indexes to build and keep in sync
- Does not fix multi-hop or abstain problems

## Use it when

Documents are full of identifiers (product codes, SKUs, ticket numbers, legal references). Usually the best default for production search.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern hybrid` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Hybrid RAG** | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "What is the annual fee for NB-GOLD-495?" --pattern hybrid --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_hybrid_rag.py`](../../tests/test_hybrid_rag.py)
