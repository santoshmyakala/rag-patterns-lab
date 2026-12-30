# Naive RAG

The baseline every other pattern is measured against: embed the question, take the most similar chunks, and let the LLM answer from them. One retrieval, one LLM call.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Naive RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Index time: split documents into chunks by section and embed them into a vector index.
2. Embed the question with the same model.
3. Take the top-k chunks by cosine similarity.
4. Ask the LLM to answer only from those chunks, or say it does not know.

## Strengths

- Cheapest and fastest: one embedding and one LLM call
- Easy to build, debug and explain
- Good enough for direct questions whose answer sits in one chunk

## Trade-offs

- Misses exact terms that embeddings blur (product codes, IDs, rare names)
- Cannot connect facts that live in different documents
- Always retrieves, even for questions that need no documents
- Uses whatever comes back, relevant or not

## Use it when

You need a first version quickly, questions are simple and the documents are clean.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern naive` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Naive RAG** | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "What is the interest rate on Flex Savings?" --pattern naive --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_naive_rag.py`](../../tests/test_naive_rag.py)
