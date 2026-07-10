"""Port: the searchable store of indexed knowledge.

Chunking, embedding and vector storage are implementation details hidden
behind this interface — the core only cares that documents go in and relevant
passages come out.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from esorag.domain.entities import LoadedDocument, Passage


class KnowledgeBase(ABC):
    """Stores documents and retrieves the passages relevant to a query."""

    @abstractmethod
    def add(self, documents: list[LoadedDocument]) -> int:
        """Chunk, embed and store ``documents``. Return the number of chunks added."""
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Passage]:
        """Return the ``k`` passages most relevant to ``query``, best first."""
        raise NotImplementedError
