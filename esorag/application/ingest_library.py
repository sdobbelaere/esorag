"""Use case: ingest a directory of source texts into the knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from esorag.domain.ports.document_loader import DocumentLoader
from esorag.domain.ports.knowledge_base import KnowledgeBase


@dataclass(frozen=True)
class IngestResult:
    """Summary of what an ingest run indexed."""

    document_count: int
    chunk_count: int


@dataclass
class IngestLibrary:
    """Loads documents from disk and adds them to the knowledge base."""

    loader: DocumentLoader
    knowledge_base: KnowledgeBase

    def execute(self, documents_dir: Path) -> IngestResult:
        documents = self.loader.load(documents_dir)
        chunk_count = self.knowledge_base.add(documents)
        return IngestResult(
            document_count=len(documents),
            chunk_count=chunk_count,
        )
