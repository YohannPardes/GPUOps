"""Jev, TypeSafe's decision-only model: about 300 ms and $0.00002 a call."""

from typing import Any

import httpx

from gpuops.decisions.base import DecisionModel, DecisionUnavailable, fits
from gpuops.domain.decisions import Decision, Question

# GUESSED: the endpoint, Bearer auth and the three question types (noul, choice, score) match TypeSafe's public
# description, but the body below and the answer fields read in _from_jev were guessed from the test fake, not
# from Jev's OpenAPI spec. Check them against docs.typesafe.ai with the `integration` tests before relying on Jev;
# until then a wrong guess only makes Jev unavailable, and each chain moves on to its next answerer.
JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-latest"  # GUESSED: OpenRouter lists the model as jev-1.13


class JevDecisionModel(DecisionModel):
    """Answers through the Jev API. DecisionUnavailable when it is down, refuses, or answers off the questions."""

    def __init__(self, api_key: str, client: httpx.Client | None = None, timeout_s: float = 15) -> None:
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout_s)

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        if not questions:
            return {}
        body = {"model": JEV_MODEL, "state": state, "questions": {k: _to_jev(q) for k, q in questions.items()}}
        try:
            response = self._client.post(JEV_URL, json=body, headers={"Authorization": f"Bearer {self._api_key}"})
            response.raise_for_status()
            answers = response.json()["answers"]
            decisions = {key: _from_jev(answers[key]) for key in questions}
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as e:  # down, refused, or a malformed answer
            raise DecisionUnavailable(str(e)) from e
        if not all(fits(questions[k], d) for k, d in decisions.items()):
            raise DecisionUnavailable("Jev's answers don't match the questions")
        return decisions


def _to_jev(question: Question) -> dict[str, Any]:
    """Jev calls a yes/no question "noul" and a choice's options its "criteria"."""
    if question.type == "yes_no":
        return {"type": "noul", "instructions": question.instructions}
    if question.type == "choice":
        return {"type": "choice", "instructions": question.instructions, "criteria": question.options}
    return {"type": "score", "instructions": question.instructions, "levels": question.levels}


def _from_jev(answer: dict[str, Any]) -> Decision:
    if answer["type"] == "noul":
        p = float(answer["noul"])  # the probability of "yes"
        return Decision(value=p >= 0.5, confidence=max(p, 1 - p))
    if answer["type"] == "choice":
        return Decision(value=answer["choice"], confidence=answer["confidence"], probabilities=answer["probabilities"])
    return Decision(value=float(answer["score"]), confidence=answer["confidence"])
