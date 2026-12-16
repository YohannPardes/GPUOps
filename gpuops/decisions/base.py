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


def fits(question: Question, decision: Decision) -> bool:
    """Whether the value has the question's type: a bool, one of the options, or a level index in range."""
    value = decision.value
    if question.type == "yes_no":
        return isinstance(value, bool)
    if question.type == "choice":
        return isinstance(value, str) and value in question.options
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= len(question.levels) - 1
