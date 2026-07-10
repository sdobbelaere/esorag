"""Composition root — settings and dependency wiring.

This is the only module that knows about both the use cases and the concrete
adapters. Everything inward of here depends on ports, not implementations
(the same instinct as swapping a backend behind Django settings).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from esorag.application.ask_question import AskQuestion
from esorag.application.ingest_library import IngestLibrary
from esorag.infrastructure.llm.ollama_language_model import OllamaLanguageModel
from esorag.infrastructure.loaders.llama_file_loader import LlamaFileLoader
from esorag.infrastructure.vectorstore.chroma_knowledge_base import ChromaKnowledgeBase


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, with sensible local-first defaults."""

    project_root: Path
    embed_model: str = "BAAI/bge-small-en-v1.5"
    llm_model: str = "llama3.2:3b"
    top_k: int = 5

    @property
    def index_dir(self) -> Path:
        return self.project_root / ".esorag" / "chroma"


@dataclass(frozen=True)
class Container:
    """The wired-up use cases, ready to run."""

    ingest: IngestLibrary
    ask: AskQuestion


def default_settings() -> Settings:
    return Settings(project_root=Path.cwd())


def build_container(settings: Settings) -> Container:
    """Construct adapters and inject them into the use cases."""
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    embed_model = HuggingFaceEmbedding(model_name=settings.embed_model)
    knowledge_base = ChromaKnowledgeBase(
        persist_dir=settings.index_dir,
        embed_model=embed_model,
    )
    loader = LlamaFileLoader()
    language_model = OllamaLanguageModel(model=settings.llm_model)

    return Container(
        ingest=IngestLibrary(loader=loader, knowledge_base=knowledge_base),
        ask=AskQuestion(
            knowledge_base=knowledge_base,
            language_model=language_model,
            top_k=settings.top_k,
        ),
    )
