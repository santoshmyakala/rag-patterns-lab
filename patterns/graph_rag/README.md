# Graph RAG

Some answers are a chain of facts spread over several documents: product, owning team, team lead, manager. Graph RAG stores those facts as a knowledge graph and walks the relations, so the whole chain arrives together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
  <img alt="Graph RAG architecture" src="architecture-light.svg">
</picture>

## How it works

1. Index time: the LLM extracts (subject, relation, object) triples from every chunk into a knowledge graph (a curated graph ships in data/graph.json; rag_core.graph.extract_graph rebuilds it with an LLM).
2. The LLM links the question to entities in the graph.
3. Walk up to 3 hops from those entities and collect the connected facts.
4. Add the top-2 text chunks for detail.
5. Answer from the facts and the text.

## Strengths

- Answers multi-hop questions that similarity search cannot
- Facts come with explicit relations, easy to explain
- Works well for organisations, products, dependencies, regulations

## Trade-offs

- Building and updating the graph costs LLM calls at index time
- Extraction errors become wrong facts
- Weak on details that are not entities or relations

## Use it when

Questions follow relationships: who owns what, what depends on what, who reports to whom.

## Results on the shared evaluation set

Offline mode (rule-based LLM, hashing embeddings), so the numbers show how the pipeline behaves, not model quality.
Run `RAG_MODE=api python -m rag_core eval --pattern graph` for real-model numbers.

| | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Graph RAG** | 71% | 82% | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 0/2 | 0/1 | 1/2 | 2.0 |
| Naive RAG (baseline) | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |

## Try it

```bash
python -m rag_core ask "Who is the manager of the person who leads the team that owns Nordlys Gold?" --pattern graph --steps
```

Code: [`pipeline.py`](pipeline.py) · Tests: [`tests/test_graph_rag.py`](../../tests/test_graph_rag.py)
