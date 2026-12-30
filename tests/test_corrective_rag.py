from patterns.corrective_rag import CorrectiveRAG

def test_abstains_when_nothing_relevant(run):
    r = run(CorrectiveRAG, "Does Nordlys Bank offer pet insurance?")
    assert "don't know" in r.answer and not r.contexts


def test_uses_only_graded_chunks(run):
    r = run(CorrectiveRAG, "What is the interest rate on Flex Savings?")
    assert "2.10" in r.answer and "grade" in r.steps[0]
