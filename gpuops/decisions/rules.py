"""Hard-coded answers: each question's default, set in code or by the caller's own logic before asking."""

from typing import Any

from gpuops.decisions.base import DecisionModel
from gpuops.domain.decisions import Decision, Question


class RuleDecisions(DecisionModel):
    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """Every question answered with its default, at full confidence. DecisionUnavailable if one has none."""
        raise NotImplementedError
