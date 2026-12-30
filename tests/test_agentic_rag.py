from patterns.agentic_rag import AgenticRAG

def test_agent_picks_tools(run):
    r = run(AgenticRAG, "Who is the manager of the person who leads the team that owns Nordlys Gold?")
    assert "Elin Sund" in r.answer
    used = [s for s in r.steps if "search_" in s]
    assert any("search_docs" in s for s in used) and any("search_graph" in s for s in used)


def test_simple_question_needs_one_tool(run):
    r = run(AgenticRAG, "How much does a SWIFT transfer cost?")
    assert "150 SEK" in r.answer and sum("search_" in s for s in r.steps) == 1
