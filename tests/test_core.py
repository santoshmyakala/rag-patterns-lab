import json

import numpy as np

from rag_core.corpus import chunk_documents, load_documents, load_image_chunks
from rag_core.embeddings import HashingEmbedder
from rag_core.evaluate import is_abstain, load_questions, score
from rag_core.graph import KnowledgeGraph
from rag_core.index import BM25Index, VectorIndex, reciprocal_rank_fusion
from rag_core.llm import OfflineLLM, parse_json_list
from rag_core.text import content_tokens, stem
from rag_core.types import Chunk, Hit, RagResult


def test_corpus_loads_text_tables_and_images():
    chunks = chunk_documents(load_documents())
    assert len(chunks) > 20
    assert any(c.kind == "table" for c in chunks)
    assert all(c.text.startswith(c.title) for c in chunks)
    images = load_image_chunks()
    assert {c.kind for c in images} == {"image"} and len(images) == 2


def test_stemming_and_tokens():
    assert stem("reports") == "report" and stem("refunds") == "refund" and stem("2.10%") == "2.10%"
    assert "1.65%" in content_tokens("Fee: 1.65% of the amount")


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed(["Flex Savings rate", "Flex Savings rate"])
    assert np.isclose(np.linalg.norm(a), 1.0) and np.allclose(a, b)


def test_bm25_finds_exact_product_code():
    chunks = chunk_documents(load_documents())
    top = BM25Index(chunks).search("NB-GOLD-495", 1)[0]
    assert top.chunk.doc_id == "cards"


def test_vector_index_ranks_relevant_chunk_first():
    chunks = chunk_documents(load_documents())
    top = VectorIndex(HashingEmbedder(), chunks).search("SWIFT transfer cost", 1)[0]
    assert top.chunk.doc_id == "transfers"


def test_rrf_rewards_agreement():
    a, b, c = (Chunk(x, "d", "t", x) for x in "abc")
    fused = reciprocal_rank_fusion([[Hit(a, 1), Hit(b, 1)], [Hit(b, 1), Hit(c, 1)]], k=3)
    assert fused[0].chunk.id == "b"


def test_graph_walks_multiple_hops():
    g = KnowledgeGraph.load()
    facts = {(t["s"], t["o"]) for t in g.neighbourhood(["Nordlys Gold"], hops=3)}
    assert ("Johan Berg", "Elin Sund") in facts


def test_parse_json_list_tolerates_prose():
    assert parse_json_list('Sure! ```json\n["a", "b"]\n```') == ["a", "b"]
    assert parse_json_list("no list here") == []


def test_offline_llm_abstains_without_evidence():
    llm = OfflineLLM()
    assert is_abstain(llm.generate("answer", question="What is the share price?", contexts=["Mortgage rates are 3.45%."]))


def test_scoring_rules():
    q = {"id": "x", "type": "single-hop", "expected": ["2.10"], "sources": ["savings-accounts"]}
    good = RagResult("p", "q", "The rate is 2.10%.", contexts=[Chunk("1", "savings-accounts", "t", "")])
    assert score(q, good)["correct"] and score(q, good)["recall"]
    oos = {"id": "y", "type": "out-of-scope", "expected": [], "abstain": True, "sources": []}
    assert score(oos, RagResult("p", "q", "I don't know based on the documents."))["correct"]


def test_eval_set_is_well_formed():
    qs = load_questions()
    assert len(qs) >= 12 and len({q["id"] for q in qs}) == len(qs)
    json.dumps(qs)
