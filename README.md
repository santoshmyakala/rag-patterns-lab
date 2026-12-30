# rag-patterns-lab

[![ci](https://github.com/santoshmyakala/rag-patterns-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/santoshmyakala/rag-patterns-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Patterns](https://img.shields.io/badge/RAG%20patterns-10-8250df)
![Dependencies](https://img.shields.io/badge/runtime%20deps-numpy%20only-lightgrey)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

Ten retrieval-augmented generation (RAG) architectures in one monorepo, built on the **same corpus**, the
**same core library** and the **same evaluation**, so the differences between them are the architecture
and nothing else.

Each pattern lives in its own folder with its pipeline, architecture diagram, README and tests. The
whole lab runs offline with no model (deterministic, used in CI) or against any OpenAI-compatible server
(Ollama, OpenAI, vLLM) with one environment variable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview-dark.svg">
  <img alt="Shared corpus and rag_core feed ten pattern folders, all scored by one evaluation" src="docs/overview-light.svg">
</picture>

## The ten patterns

| # | Pattern | Core idea | Best at | LLM calls / q | Folder |
|---|---|---|---|---|---|
| 1 | **Naive RAG** | Embed question, top-k chunks, answer | Simple direct questions, lowest cost | 1.0 | [`patterns/naive_rag`](patterns/naive_rag) |
| 2 | **Advanced RAG** | Query rewrite + multi-query before, fusion + rerank after | Vague questions, higher recall | 4.0 | [`patterns/advanced_rag`](patterns/advanced_rag) |
| 3 | **Hybrid RAG** | BM25 keywords + vectors, Reciprocal Rank Fusion | Product codes, IDs, names | 1.0 | [`patterns/hybrid_rag`](patterns/hybrid_rag) |
| 4 | **HyDE RAG** | Search with an LLM-written hypothetical answer | Short questions worded unlike the docs | 2.0 | [`patterns/hyde_rag`](patterns/hyde_rag) |
| 5 | **Corrective RAG** | Grade chunks; rewrite and re-search, or abstain | Not answering when it shouldn't | 7.7 | [`patterns/corrective_rag`](patterns/corrective_rag) |
| 6 | **Self-RAG** | Reflect: retrieve?, relevant?, supported?, retry | Grounded answers, skipping needless retrieval | 7.9 | [`patterns/self_rag`](patterns/self_rag) |
| 7 | **Adaptive RAG** | Route by complexity: none / single / multi-step | Mixed traffic at the lowest cost | 2.6 | [`patterns/adaptive_rag`](patterns/adaptive_rag) |
| 8 | **Graph RAG** | Entity linking + knowledge-graph walk | Multi-hop, relationship questions | 2.0 | [`patterns/graph_rag`](patterns/graph_rag) |
| 9 | **Agentic RAG** | Tool-calling agent chooses docs or graph search | Varied questions and sources | 2.6 | [`patterns/agentic_rag`](patterns/agentic_rag) |
| 10 | **Multimodal RAG** | Vision captions of charts indexed with text | Facts that exist only in images | 1.0 | [`patterns/multimodal_rag`](patterns/multimodal_rag) |

Every folder's README explains how the pattern works step by step, its strengths and trade-offs, when to use it,
and its own results against the naive baseline.

## Results

All ten patterns answer the same 14 questions about a fictional bank, Nordlys Bank. The questions are built so that
each pattern has something it should be good at.

| Pattern | Accuracy | Source recall | Single | Exact term | Paraphrase | Table | Multi-hop | Multi-part | Image | No retrieval | Abstain | LLM calls / q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Naive RAG | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |
| Advanced RAG | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 4.0 |
| Hybrid RAG | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 1.0 |
| HyDE RAG | 57% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | 1/2 | 2.0 |
| Corrective RAG | 64% | 82% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | 0/1 | **2/2** | 7.7 |
| Self-RAG | **71%** | 82% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | **1/1** | **2/2** | 7.9 |
| Adaptive RAG | 64% | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | 0/2 | **1/1** | 1/2 | 2.6 |
| Graph RAG | **71%** | 82% | 3/3 | 1/1 | 1/1 | 1/1 | **2/2** | 1/1 | 0/2 | 0/1 | 1/2 | 2.0 |
| Agentic RAG | **71%** | 100% | 3/3 | 1/1 | 1/1 | 1/1 | **2/2** | 1/1 | 0/2 | 0/1 | 1/2 | 2.6 |
| Multimodal RAG | **71%** | 100% | 3/3 | 1/1 | 1/1 | 1/1 | 0/2 | 1/1 | **2/2** | 0/1 | 1/2 | 1.0 |

What the table shows:

- **Multi-hop** ("who is the manager of the person who leads the team that owns Nordlys Gold?") is solved only by the two patterns that use the knowledge graph: Graph RAG and Agentic RAG.
- **Image** questions are solved only by Multimodal RAG, because only it indexes the charts.
- **Abstain**: Corrective RAG and Self-RAG grade what they retrieve, so they say "I don't know" when asked about pet insurance; the others answer anyway, with unrelated facts from the nearest chunks (mortgage limits, refunds).
- **No retrieval**: Self-RAG and Adaptive RAG notice that "What is 15% of 2000?" needs no documents.
- **Cost**: the patterns that check themselves (Corrective, Self-RAG) use 7-8 LLM calls per question, against 1 for naive RAG.

These numbers come from **offline mode**: a rule-based stand-in for the LLM and hashing embeddings, so they are
deterministic and reproducible in CI. They show how each pipeline behaves, not how good a model is. Hashing
embeddings are lexical, which is why Hybrid, HyDE and Advanced RAG tie with naive RAG here; with a real semantic
embedding model their differences on exact terms and paraphrases show up. Run the same evaluation against a real
model with `RAG_MODE=api` (below). The committed table is regenerated and checked in CI on every push.

## Which pattern should I use?

```
Is the answer usually in one chunk?
├── yes → do questions contain codes, IDs or names?      → Hybrid RAG (good production default)
│         are questions vague or worded unlike the docs? → Advanced RAG or HyDE
│         otherwise                                       → Naive RAG
└── no  → does the answer follow relationships?          → Graph RAG
          are some facts only in charts or scans?        → Multimodal RAG
          do questions vary a lot in kind?               → Adaptive RAG, or Agentic RAG with more tools
Is a wrong answer worse than no answer?                  → add Corrective RAG or Self-RAG checks on top
```

Patterns combine well: a production system is often Hybrid retrieval + reranking (Advanced) + a relevance check
(Corrective), with an Adaptive router in front.

## Architecture

### Shared core (`rag_core/`)

| Module | What it does |
|---|---|
| `corpus.py` | Loads Markdown documents, splits them by section into chunks, turns tables and image captions into their own chunks |
| `embeddings.py` | `HashingEmbedder` (offline, deterministic) and `ApiEmbedder` (any OpenAI-compatible `/embeddings`) |
| `index.py` | `VectorIndex` (cosine), `BM25Index` (Okapi BM25), `reciprocal_rank_fusion` |
| `graph.py` | In-memory knowledge graph: multi-hop neighbourhood walk, and LLM triple extraction to rebuild it |
| `llm.py` | `ApiLLM` (OpenAI-compatible chat, tool calling, vision) and `OfflineLLM` (rule-based stand-in); `CountingLLM` counts calls |
| `prompts.py` | Every prompt in one place, so patterns are easy to compare |
| `pattern.py` | Base class: timing, LLM-call counting and a tracing span around every run |
| `evaluate.py` | Scores accuracy, source recall, abstain behaviour and cost per pattern |
| `tracing.py` | Optional OpenTelemetry spans for every pattern run, retrieval and LLM call |

### One interface for every pattern

```python
class Pattern:
    name, title, summary, order
    def run(self, question: str) -> RagResult: ...   # answer, contexts, steps, llm_calls, latency
```

Patterns are discovered automatically: a new folder under `patterns/` with a `Pattern` subclass is all it takes.

### The corpus (`data/`)

Eight short documents about a fictional bank (savings, cards, fraud, mortgages, transfers, organisation, release
notes, support), one table, two charts whose facts appear nowhere in the text, a 34-fact knowledge graph and a
14-question evaluation set covering single-hop, exact term, paraphrase, table, multi-hop, multi-part, image,
no-retrieval and out-of-scope questions.

## Quick start

```bash
git clone https://github.com/santoshmyakala/rag-patterns-lab.git
cd rag-patterns-lab
pip install -r requirements-dev.txt

python -m rag_core list                                    # the ten patterns
python -m rag_core ask "What is the interest rate on Flex Savings?" --pattern hybrid --steps
python -m rag_core ask "Who is the manager of the person who leads the team that owns Nordlys Gold?" --pattern all
python -m rag_core eval                                    # the results table above
python -m pytest -q                                        # 28 tests
```

`--steps` prints the pipeline as it ran, for example for Corrective RAG:

```
[Corrective RAG] I don't know based on the documents.
  sources: - | llm calls: 9
    - retrieve 4 chunks, grade each: 0 relevant -> incorrect
    - corrective search with rewritten query: 0 more relevant chunks
    - no relevant knowledge found -> abstain
```

## Run with a real model

Any OpenAI-compatible server works. With Ollama:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
ollama pull llava                      # optional: captions the charts for Multimodal RAG

export RAG_MODE=api
export RAG_BASE_URL=http://localhost:11434/v1
export RAG_CHAT_MODEL=llama3.1
export RAG_EMBED_MODEL=nomic-embed-text
export RAG_VISION_MODEL=llava          # optional

python -m rag_core eval --out results/ollama.md
```

With OpenAI, set `RAG_BASE_URL=https://api.openai.com/v1`, `RAG_API_KEY`, `RAG_CHAT_MODEL=gpt-4o-mini`,
`RAG_EMBED_MODEL=text-embedding-3-small` and optionally `RAG_VISION_MODEL=gpt-4o-mini`.

| Variable | Default | Purpose |
|---|---|---|
| `RAG_MODE` | `offline` | `offline` (no model) or `api` |
| `RAG_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `RAG_API_KEY` | empty | API key, if the server needs one |
| `RAG_CHAT_MODEL` | `llama3.1` | Chat model; Agentic RAG needs tool-calling support |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `RAG_VISION_MODEL` | unset | Vision model; when set, charts are captioned at index time instead of using stored captions |

## Tracing

Install `requirements-tracing.txt` and set `OTEL_EXPORTER_OTLP_ENDPOINT`. Every pattern run becomes a trace with
spans for each retrieval and LLM call (`rag.<pattern>`, `rag.retrieve`, `llm.<task>`), with the pattern, query,
sources and LLM-call count as attributes. Pointed at the collector from
[agent-observability-stack](https://github.com/santoshmyakala/agent-observability-stack), the traces appear in
Langfuse, Opik, MLflow, Laminar and Jaeger.

```bash
pip install -r requirements-tracing.txt
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
python -m rag_core ask "Who does Maria Lind report to?" --pattern agentic
```

## Repository layout

```
rag_core/                 shared library: corpus, indexes, LLM clients, graph, evaluation, CLI
patterns/
  naive_rag/              pipeline.py · README.md · architecture-light.svg · architecture-dark.svg
  advanced_rag/           ...one folder per pattern, same layout
  hybrid_rag/
  hyde_rag/
  corrective_rag/
  self_rag/
  adaptive_rag/
  graph_rag/
  agentic_rag/
  multimodal_rag/
data/
  docs/                   eight Markdown documents
  images/                 two charts + stored captions
  graph.json              knowledge graph (34 facts)
  eval.jsonl              14 evaluation questions
results/                  committed offline results (checked in CI)
scripts/                  diagrams.py, pattern_docs.py, make_images.py
tests/                    core tests + one test file per pattern
```

## Adding a pattern

1. Create `patterns/my_rag/pipeline.py` with a `Pattern` subclass (`order`, `name`, `title`, `summary`, `_run`).
2. Export it from `patterns/my_rag/__init__.py` via `__all__`.
3. Add its spec to `scripts/diagrams.py` and its text to `scripts/pattern_docs.py`, then run both.
4. Add `tests/test_my_rag.py` with the behaviour the pattern exists for.

## Tests and CI

Every push and pull request runs [`ci.yml`](.github/workflows/ci.yml):

| Job | Checks |
|---|---|
| `test` | 28 tests on Python 3.10, 3.12 and 3.13: core indexes, scoring, and one behaviour test per pattern |
| `evaluate` | Runs all ten patterns on the evaluation set, regenerates diagrams and pattern READMEs, fails if the committed results are out of date, and posts the table to the job summary |

Actions are pinned to commit SHAs and Dependabot keeps them and the Python dependencies up to date.

## Design decisions

- **Same everything except the architecture.** One corpus, one chunker, one set of indexes and one prompt file, so a difference in results comes from the pattern, not from setup.
- **Offline mode as a first-class citizen.** A deterministic rule-based LLM means every pattern is tested end to end in CI with no API key, no cost and no flaky results.
- **One `generate(task, …)` call for every LLM step.** Real models get the prompt; the offline model gets structured data. Patterns never know which one they are using.
- **No framework.** Plain Python and numpy, about 1,600 lines of library and pattern code, so each pattern can be read top to bottom in one file.
- **Questions designed per pattern.** Each pattern's strength has at least one question that tests it, and the out-of-scope questions test whether a pattern knows when to stop.
- **Cost is a metric.** LLM calls per question are reported next to accuracy, because the self-checking patterns are several times more expensive.

## Limits

- Offline numbers measure pipeline logic, not answer quality; real-model results depend on the model.
- The corpus is small (about 40 chunks) so that results are easy to inspect. Patterns that pay off at scale, such as reranking, show smaller gains here.
- Indexes are in memory. For production, swap `VectorIndex` for a vector database (pgvector, Qdrant, OpenSearch) behind the same interface.
- The knowledge graph is curated from the documents; `extract_graph` rebuilds it with an LLM but extracted graphs need review.
- Corrective RAG's corrective step searches the same corpus; plug a web search into `fallback_search` for the full CRAG design.

## Licence

MIT, see [LICENSE](LICENSE).
