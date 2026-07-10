"""Domain entities and value objects — the pure core of esorag.

These types carry no dependency on LlamaIndex, Chroma, Ollama, or the CLI.
Adapters in the infrastructure layer translate to and from them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoadedDocument:
    """A source text loaded from disk, before chunking.

    One instance per unit the loader yields — often a page (PDFs) or a file.
    """

    text: str
    title: str
    source: str
    location: str | None = None


@dataclass(frozen=True)
class Citation:
    """Where a passage came from, so answers can point back to the source."""

    title: str
    source: str
    location: str | None = None


@dataclass(frozen=True)
class Passage:
    """A chunk retrieved from the knowledge base, with its provenance and score."""

    text: str
    citation: Citation
    score: float


@dataclass(frozen=True)
class Answer:
    """A generated answer grounded in retrieved passages."""

    text: str
    citations: tuple[Citation, ...]
