"""The chat LLM answering decision questions: the fallback when Jev has no key or is down."""

import json
from typing import Any, cast

from pydantic import BaseModel

from gpuops.decisions.base import DecisionModel, DecisionUnavailable, fits
from gpuops.domain.decisions import Decision, Question
from gpuops.llm.base import LlmProvider


class LlmDecisions(BaseModel):
    """The structured output asked of the chat model: one Decision per question key."""

    answers: dict[str, Decision]


class LlmDecisionModel(DecisionModel):
    """Answers with the chat model's structured output; given an Ollama provider, it is the Ollama answerer."""

    def __init__(self, llm: LlmProvider) -> None:
        self._llm = llm

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        if not questions:
            return {}
        asked = {key: q.model_dump() for key, q in questions.items()}
        prompt = (
            "Answer every question about this state, under the same keys. yes_no: value is true or false. "
            "choice: value is one option key. score: value is the expected level index, lowest is 0. "
            "confidence is your probability of being right.\n"
            f"State: {json.dumps(state)}\nQuestions: {json.dumps(asked)}"
        )
        try:
            out = cast(LlmDecisions, self._llm.chat_model().with_structured_output(LlmDecisions).invoke(prompt))
        except Exception as e:  # down, or no valid structured answer
            raise DecisionUnavailable(str(e)) from e
        if set(out.answers) != set(questions) or not all(fits(questions[k], d) for k, d in out.answers.items()):
            raise DecisionUnavailable("the answers don't match the questions")
        return out.answers
