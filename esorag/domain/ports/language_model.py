"""Port: text generation by a language model."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LanguageModel(ABC):
    """Generates a completion for a prompt."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the model's completion of ``prompt``."""
        raise NotImplementedError
