"""Adapter: load files via LlamaIndex's SimpleDirectoryReader.

Handles txt, md, pdf and epub out of the box. PDFs are split per page, so the
page number survives as the citation ``location``.
"""

from __future__ import annotations

from pathlib import Path

from llama_index.core import SimpleDirectoryReader

from esorag.domain.entities import LoadedDocument
from esorag.domain.ports.document_loader import DocumentLoader


class LlamaFileLoader(DocumentLoader):
    """Loads a directory of source texts into domain documents."""

    def load(self, path: Path) -> list[LoadedDocument]:
        reader = SimpleDirectoryReader(input_dir=str(path), recursive=True)
        return [
            LoadedDocument(
                text=doc.text,
                title=(doc.metadata or {}).get("file_name", "unknown"),
                source=(doc.metadata or {}).get("file_path", str(path)),
                location=(doc.metadata or {}).get("page_label"),
            )
            for doc in reader.load_data()
        ]
