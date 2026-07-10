"""Unit tests for grounded-prompt construction."""

from __future__ import annotations

from esorag.application.prompts import build_grounded_prompt
from esorag.domain.entities import Citation, Passage


def _passage(text: str, title: str) -> Passage:
    return Passage(text=text, citation=Citation(title=title, source=title), score=1.0)


def test_numbers_passages_and_includes_the_question() -> None:
    passages = [_passage("first", "A"), _passage("second", "B")]

    prompt = build_grounded_prompt("my question?", passages)

    assert "[1] A: first" in prompt
    assert "[2] B: second" in prompt
    assert "my question?" in prompt
