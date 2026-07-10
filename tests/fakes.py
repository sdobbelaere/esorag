"""In-memory fakes for the domain ports.

Because the use cases depend on ports (abstractions), we can exercise all the
RAG logic with these fakes — no embedding model, vector store, or LLM required.
This is the payoff of the onion architecture: fast, deterministic tests.
"""

from __future__ import annotations

from pathlib import Path

from esorag.domain.entities import LoadedDocument, Passage
from esorag.domain.ports.document_loader import DocumentLoader
from esorag.domain.ports.knowledge_base import KnowledgeBase
from esorag.domain.ports.language_model import LanguageModel


class FakeDocumentLoader(DocumentLoader):
    """Returns a preset list of documents and records the paths it was asked for."""

    def __init__(self, documents: list[LoadedDocument]) -> None:
        self._documents = documents
        self.loaded_paths: list[Path] = []

    def load(self, path: Path) -> list[LoadedDocument]:
        self.loaded_paths.append(path)
        return list(self._documents)


class FakeKnowledgeBase(KnowledgeBase):
    """Returns preset passages from ``search`` and records how it was used."""

    def __init__(
        self,
        passages: list[Passage] | None = None,
        chunks_added: int = 0,
    ) -> None:
        self._passages = passages or []
        self._chunks_added = chunks_added
        self.added: list[list[LoadedDocument]] = []
        self.searches: list[tuple[str, int]] = []

    def add(self, documents: list[LoadedDocument]) -> int:
        self.added.append(list(documents))
        return self._chunks_added

    def search(self, query: str, k: int = 5) -> list[Passage]:
        self.searches.append((query, k))
        return list(self._passages)


class FakeLanguageModel(LanguageModel):
    """Returns a canned response and records every prompt it received."""

    def __init__(self, response: str = "a grounded answer") -> None:
        self._response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._response
