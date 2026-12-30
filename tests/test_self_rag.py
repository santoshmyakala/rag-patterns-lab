from patterns.self_rag import SelfRAG

def test_skips_retrieval_when_not_needed(run):
    r = run(SelfRAG, "What is 15% of 2000?")
    assert r.answer == "300" and not r.retrieved and not r.contexts


def test_critiques_before_answering(run):
    r = run(SelfRAG, "What is the foreign transaction fee on Nordlys Debit?")
    assert "1.65%" in r.answer and any("critique -> supported" in s for s in r.steps)


def test_abstains_out_of_scope(run):
    assert "don't know" in run(SelfRAG, "Does Nordlys Bank offer pet insurance?").answer
