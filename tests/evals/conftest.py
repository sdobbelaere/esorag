"""Fixtures for evals — the checks that run the *real* pipeline.

Unlike the unit tests, these build the actual container (local embeddings +
Chroma + Ollama) and query a live model. They:

* index the bundled sample corpus into a throwaway temp index, and
* skip automatically if Ollama (or the model) is not available, so they never
  break a plain ``pytest`` run for someone who just wants the unit suite.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from esorag.application.ask_question import AskQuestion

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_DIR = _REPO_ROOT / "sample_documents"


def _ollama_has_model(model: str, base_url: str = "http://localhost:11434") -> bool:
    """Return True if the Ollama server is up and ``model`` is pulled."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2) as response:
            payload = json.load(response)
    except OSError:
        return False
    names = {entry.get("name", "") for entry in payload.get("models", [])}
    return any(name == model or name.startswith(model) for name in names)


@pytest.fixture(scope="session")
def ask(tmp_path_factory: pytest.TempPathFactory) -> AskQuestion:
    """A real AskQuestion use case, backed by a fresh index of the sample corpus."""
    # Imported here, not at module top, so the heavy ML stack loads only when
    # evals actually run — keeping the default fast suite torch-free.
    from esorag.config import Settings, build_container

    settings = Settings(project_root=tmp_path_factory.mktemp("eval_index"))
    if not _ollama_has_model(settings.llm_model):
        pytest.skip(
            f"Ollama model {settings.llm_model!r} unavailable on localhost:11434"
        )
    container = build_container(settings)
    container.ingest.execute(_SAMPLE_DIR)
    return container.ask
