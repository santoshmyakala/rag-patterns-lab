"""Self-RAG: the model reflects at each step.

1. Retrieve?   decide whether the question needs documents at all
2. Relevant?   grade each retrieved chunk (keep only relevant ones)
3. Supported?  critique the draft answer against the chunks
4. If unsupported, retrieve more and try again; after the last try, abstain.

The original Self-RAG trains special reflection tokens into the model; this implementation uses
prompted reflection steps instead, which works with any chat model.
"""
from rag_core import prompts
from rag_core.pattern import Pattern
from rag_core.types import RagResult


class SelfRAG(Pattern):
    order = 6
    name = "self_rag"
    title = "Self-RAG"
    summary = "Decide whether to retrieve, grade chunks, critique the answer against them, retry or abstain."
    attempts = 2

    def _run(self, question: str, result: RagResult) -> None:
        need = self.llm.generate("decide_retrieval", prompts.decide_retrieval(question), question=question)
        if not need.lower().startswith("y"):
            result.retrieved = False
            result.answer = self.llm.generate("answer_direct", prompts.answer_direct(question), question=question)
            result.steps.append("reflect: retrieval not needed -> answer directly")
            return
        result.steps.append("reflect: retrieval needed")

        k = self.top_k
        for attempt in range(1, self.attempts + 1):
            chunks = [h.chunk for h in self.retrieve(question, k)]
            relevant = [c for c in chunks if self.llm.generate(
                "grade", prompts.grade(question, c.text), question=question, context=c.text).lower().startswith("y")]
            result.steps.append(f"attempt {attempt}: retrieve top-{k}, {len(relevant)} relevant")
            if not relevant:
                k *= 2
                continue
            texts = [c.text for c in relevant]
            draft = self.generate_answer(question, relevant)
            verdict = self.llm.generate("critique", prompts.critique(question, draft, texts),
                                        question=question, answer=draft, contexts=texts)
            result.steps.append(f"attempt {attempt}: critique -> {verdict}")
            if verdict.lower().startswith("supported"):
                result.contexts, result.answer = relevant, draft
                return
            k *= 2
        result.answer = prompts.IDK
        result.steps.append("no supported answer after retries -> abstain")
