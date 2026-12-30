from patterns.multimodal_rag import MultimodalRAG

def test_answers_from_a_chart(run):
    r = run(MultimodalRAG, "What was the Flex Savings interest rate in Q1 2025?")
    assert "3.00" in r.answer and any(c.kind == "image" for c in r.contexts)


def test_second_chart(run):
    r = run(MultimodalRAG, "Which support line had the longest average phone wait time in November 2026?")
    assert "mortgage" in r.answer.lower()
