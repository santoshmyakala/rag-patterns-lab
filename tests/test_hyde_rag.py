from patterns.hyde_rag import HyDERAG

def test_searches_with_hypothetical_document(run):
    r = run(HyDERAG, "How much does a SWIFT transfer cost?")
    assert "150 SEK" in r.answer
    assert r.steps[0].startswith("hypothetical document") and r.llm_calls == 2
