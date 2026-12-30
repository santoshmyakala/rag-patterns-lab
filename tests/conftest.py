import pytest

from rag_core.embeddings import HashingEmbedder
from rag_core.kb import KnowledgeBase
from rag_core.llm import OfflineLLM


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase.build(HashingEmbedder())


@pytest.fixture(scope="session")
def llm():
    return OfflineLLM()


@pytest.fixture
def run(kb, llm):
    """run(PatternClass, question) -> RagResult"""
    def _run(cls, question):
        return cls(kb, llm).run(question)
    return _run
