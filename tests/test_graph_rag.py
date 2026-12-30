from patterns.graph_rag import GraphRAG

def test_answers_multi_hop_through_the_graph(run):
    r = run(GraphRAG, "Who does the leader of the team that handles unauthorised transaction refunds report to?")
    assert "Erik Holm" in r.answer and r.contexts[0].kind == "graph"


def test_second_chain(run):
    r = run(GraphRAG, "Who is the manager of the person who leads the team that owns Nordlys Gold?")
    assert "Elin Sund" in r.answer
