"""Unit tests for the IngestLibrary use case."""

from __future__ import annotations

from pathlib import Path

from esorag.application.ingest_library import IngestLibrary
from esorag.domain.entities import LoadedDocument
from tests.fakes import FakeDocumentLoader, FakeKnowledgeBase


def test_loads_documents_adds_them_and_reports_counts() -> None:
    documents = [
        LoadedDocument(text="a", title="t", source="s"),
        LoadedDocument(text="b", title="t", source="s"),
    ]
    loader = FakeDocumentLoader(documents)
    knowledge_base = FakeKnowledgeBase(chunks_added=5)

    result = IngestLibrary(loader, knowledge_base).execute(Path("documents"))

    assert result.document_count == 2
    assert result.chunk_count == 5
    assert knowledge_base.added == [documents]
    assert loader.loaded_paths == [Path("documents")]
