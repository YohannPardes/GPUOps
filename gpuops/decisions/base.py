"""The decision model: cheap typed answers that spare chat-LLM calls. Jev first, the chat LLM as fallback."""

from abc import ABC, abstractmethod
from typing import Any

from gpuops.domain.decisions import Decision, Question


class DecisionUnavailable(Exception):
    """The model couldn't answer (down, no key, invalid answer). The caller falls back to its safe default."""


class DecisionModel(ABC):
    @abstractmethod
    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """One Decision per question key, all in one call. Raises DecisionUnavailable."""
