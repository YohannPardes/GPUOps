"""The chat LLM answering decision questions: the fallback when Jev has no key or is down."""

from typing import Any

from pydantic import BaseModel

from gpuops.decisions.base import DecisionModel
from gpuops.domain.decisions import Decision, Question
from gpuops.llm.base import LlmProvider


class LlmDecisions(BaseModel):
    """The structured output asked of the chat model: one Decision per question key."""

    answers: dict[str, Decision]


class LlmDecisionModel(DecisionModel):
    def __init__(self, llm: LlmProvider) -> None:
        self._llm = llm

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        raise NotImplementedError
