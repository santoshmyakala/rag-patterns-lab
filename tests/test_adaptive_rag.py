from patterns.adaptive_rag import AdaptiveRAG

def test_routes_by_complexity(run):
    assert run(AdaptiveRAG, "What is 15% of 2000?").steps[0] == "route -> none"
    assert run(AdaptiveRAG, "How much does a SWIFT transfer cost?").steps[0] == "route -> single"
    multi = run(AdaptiveRAG, "What is the Fixed 12 interest rate and what is the minimum deposit for Fixed 12?")
    assert multi.steps[0] == "route -> multi" and "2.85" in multi.answer and "10,000" in multi.answer
