"""The decision model: typed answers to small questions. Jev, the hosted LLM, Ollama and hard-coded rules all
implement it; FallbackDecisions chains them in the order config.yaml gives for each need."""

from abc import ABC, abstractmethod
from typing import Any

from gpuops.domain.decisions import Decision, Question


class DecisionUnavailable(Exception):
    """The model couldn't answer (down, no key, invalid answer, no default). A chain moves on to the next one."""


class DecisionModel(ABC):
    @abstractmethod
    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """One Decision per question key, all in one call. Raises DecisionUnavailable."""
