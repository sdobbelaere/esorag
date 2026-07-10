"""Unit tests for the AskQuestion use case — the heart of the RAG flow."""

from __future__ import annotations

from esorag.application.ask_question import AskQuestion
from esorag.domain.entities import Citation, Passage
from tests.fakes import FakeKnowledgeBase, FakeLanguageModel


def _passage(text: str, title: str = "src", location: str | None = None) -> Passage:
    citation = Citation(title=title, source=title, location=location)
    return Passage(text=text, citation=citation, score=0.9)


def test_refuses_when_nothing_is_retrieved() -> None:
    knowledge_base = FakeKnowledgeBase(passages=[])
    language_model = FakeLanguageModel()

    answer = AskQuestion(knowledge_base, language_model).execute("anything?")

    assert "don't know" in answer.text.lower()
    assert answer.citations == ()
    # The model must not be invoked when there is no context to ground it.
    assert language_model.prompts == []


def test_generates_and_strips_the_answer() -> None:
    knowledge_base = FakeKnowledgeBase(passages=[_passage("vibration text")])
    language_model = FakeLanguageModel(response="  the answer  ")

    answer = AskQuestion(knowledge_base, language_model).execute("about vibration?")

    assert answer.text == "the answer"
    assert len(answer.citations) == 1


def test_prompt_contains_the_question_and_retrieved_text() -> None:
    passage = _passage("polarity text", title="kyb")
    knowledge_base = FakeKnowledgeBase(passages=[passage])
    language_model = FakeLanguageModel()

    AskQuestion(knowledge_base, language_model).execute("what about polarity?")

    prompt = language_model.prompts[0]
    assert "polarity text" in prompt
    assert "what about polarity?" in prompt


def test_dedupes_citations_preserving_order() -> None:
    passages = [
        _passage("t1", title="A"),
        _passage("t2", title="B"),
        _passage("t3", title="A"),  # same source as the first
    ]
    knowledge_base = FakeKnowledgeBase(passages=passages)

    answer = AskQuestion(knowledge_base, FakeLanguageModel()).execute("q")

    assert [citation.title for citation in answer.citations] == ["A", "B"]


def test_passes_top_k_through_to_search() -> None:
    knowledge_base = FakeKnowledgeBase(passages=[_passage("x")])

    AskQuestion(knowledge_base, FakeLanguageModel(), top_k=3).execute("q")

    assert knowledge_base.searches == [("q", 3)]
