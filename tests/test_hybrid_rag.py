from patterns.hybrid_rag import HybridRAG

def test_keyword_side_finds_product_code(run):
    r = run(HybridRAG, "What is the annual fee for NB-GOLD-495?")
    assert "495" in r.answer and r.sources[0] == "cards"
    assert any(s.startswith("BM25") for s in r.steps)
