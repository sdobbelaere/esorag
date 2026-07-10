"""Prompt construction for grounded question answering.

Turning retrieved passages into a prompt is application logic, so it lives
here rather than in an adapter.
"""

from __future__ import annotations

from esorag.domain.entities import Passage

_TEMPLATE = """\
You are a careful study companion for esoteric texts (hermetics, resonance,
out-of-body / astral work, and related traditions).

Answer the question using ONLY the context passages below. If the context does
not contain the answer, say so plainly — do not invent. Refer to the sources
you use by their bracketed number, e.g. [1].

Context:
{context}

Question: {question}

Grounded answer:"""


def build_grounded_prompt(question: str, passages: list[Passage]) -> str:
    """Assemble a grounding prompt from a question and its retrieved passages."""
    blocks = [
        f"[{i}] {passage.citation.title}: {passage.text}"
        for i, passage in enumerate(passages, start=1)
    ]
    return _TEMPLATE.format(context="\n\n".join(blocks), question=question)
