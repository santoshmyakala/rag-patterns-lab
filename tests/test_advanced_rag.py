from patterns.advanced_rag import AdvancedRAG

def test_rewrites_fuses_and_reranks(run):
    r = run(AdvancedRAG, "I lost my card, what should I do?")
    assert "freeze" in r.answer.lower()
    assert len(r.contexts) == AdvancedRAG.keep
    assert any(s.startswith("pre-retrieval") for s in r.steps) and any(s.startswith("post-retrieval") for s in r.steps)
    assert r.llm_calls == 4  # rewrite + multi-query + rerank + answer
