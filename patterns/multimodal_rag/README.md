# Multimodal RAG

Some facts exist only in charts, screenshots or scanned tables. Multimodal RAG makes images searchable next to text, so those facts can be found.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Multimodal RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Index time: a vision model captions every image, including its title, every label and value, and the trend. Offline, the stored captions in data/images/captions.json are used.
2. Embed the captions into the same index as text and table chunks; build a keyword index over all of them.
3. Hybrid search over the combined index.
4. Answer from text, tables and image captions; image hits are reported as sources.

## Strengths

- Answers questions whose facts live only in charts or images
- Caption-then-embed works with any text embedding model
- Captions are readable and can be reviewed

## Trade-offs

- Captioning costs one vision call per image at index time
- Small values can be misread; captions need spot checks
- The alternative, multimodal embeddings (such as CLIP), needs an image-capable embedding model

## Use it when

Reports, dashboards, slide decks or scanned documents carry key numbers in images.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern multimodal` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Multimodal RAG** | 71% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 2/2 | 0/1 | 1/2 | 1.0 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "What was the Flex Savings interest rate in Q1 2025?" --pattern multimodal --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_multimodal_rag.py`](../../tests/test_multimodal_rag.py)
