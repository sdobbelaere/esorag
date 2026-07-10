"""Use case: answer a question, grounded in the indexed library.

This is the heart of the RAG flow, kept deliberately explicit:
retrieve relevant passages -> build a grounded prompt -> generate an answer.
"""

from __future__ import annotations

from dataclasses import dataclass

from esorag.application.prompts import build_grounded_prompt
from esorag.domain.entities import Answer
from esorag.domain.ports.knowledge_base import KnowledgeBase
from esorag.domain.ports.language_model import LanguageModel

_NO_CONTEXT = "I don't know — I couldn't find anything about that in the library."


@dataclass
class AskQuestion:
    """Retrieval-augmented question answering over the knowledge base."""

    knowledge_base: KnowledgeBase
    language_model: LanguageModel
    top_k: int = 5

    def execute(self, question: str) -> Answer:
        passages = self.knowledge_base.search(question, k=self.top_k)
        if not passages:
            return Answer(text=_NO_CONTEXT, citations=())

        prompt = build_grounded_prompt(question, passages)
        text = self.language_model.generate(prompt)

        # Preserve order, drop duplicate citations.
        citations = tuple(dict.fromkeys(passage.citation for passage in passages))
        return Answer(text=text.strip(), citations=citations)
