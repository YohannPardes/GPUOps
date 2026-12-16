"""Tries decision models in order until one answers."""

from typing import Any

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.decisions import Decision, Question


class FallbackDecisions(DecisionModel):
    def __init__(self, models: list[DecisionModel]) -> None:
        self._models = models

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """The answers of the first model that doesn't raise DecisionUnavailable; the later ones aren't asked.
        DecisionUnavailable when none answers."""
        for model in self._models:
            try:
                return model.decide(state, questions)
            except DecisionUnavailable:
                continue
        raise DecisionUnavailable("no model in the chain could answer")
