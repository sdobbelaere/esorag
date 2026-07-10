"""Adapter: a LanguageModel backed by a local Ollama model."""

from __future__ import annotations

from llama_index.llms.ollama import Ollama

from esorag.domain.ports.language_model import LanguageModel


class OllamaLanguageModel(LanguageModel):
    """Generates text with a model served locally by Ollama."""

    def __init__(
        self, model: str = "llama3.2:3b", request_timeout: float = 120.0
    ) -> None:
        self._llm = Ollama(model=model, request_timeout=request_timeout)

    def generate(self, prompt: str) -> str:
        return str(self._llm.complete(prompt))
