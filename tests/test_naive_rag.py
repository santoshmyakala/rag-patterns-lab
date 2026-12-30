from patterns.naive_rag import NaiveRAG

def test_answers_a_simple_fact(run):
    r = run(NaiveRAG, "What is the interest rate on Flex Savings?")
    assert "2.10" in r.answer and r.llm_calls == 1 and "savings-accounts" in r.sources


def test_cannot_see_images(run):
    r = run(NaiveRAG, "What was the Flex Savings interest rate in Q1 2025?")
    assert "3.00" not in r.answer
