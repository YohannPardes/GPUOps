"""Hard-coded answers: each question's default, set in code or by the caller's own logic before asking."""

from typing import Any

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.decisions import Decision, Question


class RuleDecisions(DecisionModel):
    """Answers with each question's default: the last resort of a chain, needing no model."""

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """Every question answered with its default, at full confidence. DecisionUnavailable if one has none."""
        missing = [key for key, q in questions.items() if q.default is None]
        if missing:
            raise DecisionUnavailable(f"no hard-coded answer for {missing}")
        return {key: Decision(value=q.default, confidence=1) for key, q in questions.items() if q.default is not None}
