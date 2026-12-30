"""Prompt templates. Kept in one place so patterns are easy to compare."""
from __future__ import annotations

SYSTEM = ("You are a careful assistant for Nordlys Bank, a fictional bank. Answer only from the provided "
          "context. If the context does not contain the answer, say you don't know.")

IDK = "I don't know based on the documents."


def _ctx(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))


def answer(question: str, contexts: list[str]) -> str:
    return (f"Context:\n{_ctx(contexts)}\n\nQuestion: {question}\n\n"
            f"Answer in one or two sentences using only the context. If it is not there, reply exactly: {IDK}")


def answer_direct(question: str) -> str:
    return f"Question: {question}\nAnswer briefly. No documents are needed for this."


def rewrite(question: str) -> str:
    return ("Rewrite the question as a precise search query for a bank's product documentation. "
            f"Expand abbreviations and add likely synonyms. Return only the query.\n\nQuestion: {question}")


def multi_query(question: str, n: int = 3) -> str:
    return (f"Write {n} different search queries that would find documents answering the question. "
            f'Return a JSON list of strings only.\n\nQuestion: {question}')


def hyde(question: str) -> str:
    return ("Write a short passage (3 sentences) from a bank's product documentation that would answer "
            f"the question. Invent plausible details; it is only used for search.\n\nQuestion: {question}")


def grade(question: str, context: str) -> str:
    return ("Is this document relevant to answering the question? Reply with exactly yes or no.\n\n"
            f"Question: {question}\n\nDocument:\n{context}")


def rerank(question: str, passages: list[str]) -> str:
    return ("Score how useful each passage is for answering the question, from 0 to 10. "
            f"Return a JSON list of numbers, one per passage, in order.\n\nQuestion: {question}\n\n{_ctx(passages)}")


def decide_retrieval(question: str) -> str:
    return ("Does answering this question need Nordlys Bank's documents (products, fees, policies, people)? "
            f"Reply with exactly yes or no.\n\nQuestion: {question}")


def critique(question: str, answer_text: str, contexts: list[str]) -> str:
    return ("Is every claim in the answer supported by the context? Reply with exactly supported or unsupported.\n\n"
            f"Context:\n{_ctx(contexts)}\n\nQuestion: {question}\nAnswer: {answer_text}")


def route(question: str) -> str:
    return ("Classify the question for a bank assistant. Reply with exactly one word:\n"
            "none   - general question, no documents needed\n"
            "single - one fact from the documents\n"
            "multi  - needs several facts combined, or a chain of facts\n\n"
            f"Question: {question}")


def decompose(question: str) -> str:
    return ("Break the question into 2 or 3 simpler sub-questions that can each be answered from documents. "
            f"Return a JSON list of strings only.\n\nQuestion: {question}")


def entities(question: str, candidates: list[str]) -> str:
    return ("Which of these known entities does the question mention or depend on? "
            f"Return a JSON list using names from the list only.\n\nEntities: {', '.join(candidates)}\n\n"
            f"Question: {question}")


def extract_triples(text: str) -> str:
    return ("Extract facts as (subject, relation, object) triples about products, teams, people and policies. "
            'Return a JSON list of [subject, relation, object] lists only.\n\n' + text)


def caption() -> str:
    return ("Describe this image for search: give its title, every label, number and value you can read, "
            "and the main trend. Be factual and complete.")


AGENT_SYSTEM = (SYSTEM + " You can call tools to search the documents and the knowledge graph. "
                "Search before answering. When you have enough facts, answer in one or two sentences.")
