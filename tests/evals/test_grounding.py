"""Evals: quality checks on real model output.

These assert *properties* of the answer, not exact text — model output is
non-deterministic, so we check that it is grounded (mentions what the source
says) and that it refuses when the corpus does not cover the question.

Run explicitly:  pytest -m eval
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from esorag.application.ask_question import AskQuestion

pytestmark = pytest.mark.eval

_REFUSAL_SIGNALS = (
    "does not",
    "doesn't",
    "not mention",
    "no mention",
    "not contain",
    "not provide",
    "not include",
    "don't know",
    "cannot find",
    "no information",
)


def test_vibration_answer_is_grounded(ask: AskQuestion) -> None:
    answer = ask.execute("What does the hermetic principle of vibration say?")
    assert "vibrat" in answer.text.lower(), answer.text


def test_answer_cites_the_sample_source(ask: AskQuestion) -> None:
    answer = ask.execute("What does the principle of correspondence say?")
    assert answer.citations
    assert any("kybalion" in citation.title.lower() for citation in answer.citations)


def test_refuses_when_out_of_corpus(ask: AskQuestion) -> None:
    answer = ask.execute(
        "What breathing techniques does the text give for inducing an "
        "out-of-body experience?"
    )
    text = answer.text.lower()
    assert any(signal in text for signal in _REFUSAL_SIGNALS), answer.text
