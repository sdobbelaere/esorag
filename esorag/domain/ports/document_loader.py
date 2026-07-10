"""Port: load source texts from disk into domain documents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from esorag.domain.entities import LoadedDocument


class DocumentLoader(ABC):
    """Turns files on disk into :class:`LoadedDocument` instances."""

    @abstractmethod
    def load(self, path: Path) -> list[LoadedDocument]:
        """Load every supported text under ``path`` into domain documents."""
        raise NotImplementedError
