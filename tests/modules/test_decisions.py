"""The DecisionModel contract. Jev runs against a local fake of its documented HTTP API (the real one under the
`integration` marker, with JEV_DECISION_MODEL_KEY); the chat-LLM fallback runs on FakeLlm."""

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.decisions.jev import JevDecisionModel
from gpuops.decisions.llm import LlmDecisionModel
from gpuops.domain.decisions import Choice, Question, Score, YesNo
from tests.fakes import FakeLlm

STATE = {"log_tail": ["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"], "exit_code": 1}
QUESTIONS: dict[str, Question] = {
    "investigate": YesNo(instructions="Does this failure need a full investigation?"),
    "category": Choice(
        instructions="What kind of failure is this?",
        options={"cuda_oom": "out of GPU memory", "driver": "driver or CUDA mismatch", "code": "a bug in the job"},
    ),
    "severity": Score(instructions="How severe is it?", levels=["info", "warning", "critical"]),
}


def jev_server(request: httpx.Request) -> httpx.Response:
    """Answers like the documented Jev API: noul, choice and score answers for whatever is asked."""
    asked = json.loads(request.content)["questions"]
    answers: dict[str, Any] = {}
    for key, q in asked.items():
        if q["type"] == "noul":
            answers[key] = {"type": "noul", "noul": 0.9}
        elif q["type"] == "choice":
            options = list(q["criteria"])
            probabilities = {o: (0.8 if i == 0 else 0.2 / (len(options) - 1)) for i, o in enumerate(options)}
            answers[key] = {"type": "choice", "choice": options[0], "confidence": 0.8, "probabilities": probabilities}
        else:
            answers[key] = {
                "type": "score",
                "score": 1.7,
                "confidence": 0.6,
                "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
            }
    return httpx.Response(200, json={"model": "jev-latest", "answers": answers, "usage": {}})


def jev(healthy: bool) -> DecisionModel:
    handler = jev_server if healthy else (lambda _: httpx.Response(503))
    return JevDecisionModel("test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))


def llm(healthy: bool) -> DecisionModel:
    answers = {
        "investigate": {"value": True, "confidence": 0.9},
        "category": {"value": "cuda_oom", "confidence": 0.8},
        "severity": {"value": 2.0, "confidence": 0.7},
    }
    return LlmDecisionModel(FakeLlm(answers=[{"answers": answers}] if healthy else []))


@pytest.fixture(params=[jev, llm], ids=["jev", "llm"])
def make(request: pytest.FixtureRequest) -> Callable[[bool], DecisionModel]:
    factory: Callable[[bool], DecisionModel] = request.param
    return factory


def test_every_question_gets_an_answer_of_its_type(make: Callable[[bool], DecisionModel]) -> None:
    decisions = make(True).decide(STATE, QUESTIONS)

    assert set(decisions) == set(QUESTIONS)
    assert isinstance(decisions["investigate"].value, bool)
    assert decisions["category"].value in QUESTIONS["category"].options  # type: ignore[union-attr]
    assert isinstance(decisions["severity"].value, float)
    assert 0 <= decisions["severity"].value <= 2  # a level index


def test_confidences_are_probabilities(make: Callable[[bool], DecisionModel]) -> None:
    decisions = make(True).decide(STATE, QUESTIONS)

    assert all(0 <= d.confidence <= 1 for d in decisions.values())
    probabilities = decisions["category"].probabilities
    if probabilities:  # optional, but when given they cover the options and sum to 1
        assert set(probabilities) <= set(QUESTIONS["category"].options)  # type: ignore[union-attr]
        assert sum(probabilities.values()) == pytest.approx(1, abs=0.01)


def test_a_model_that_cannot_answer_says_so(make: Callable[[bool], DecisionModel]) -> None:
    with pytest.raises(DecisionUnavailable):
        make(False).decide(STATE, QUESTIONS)


def test_no_questions_no_answers(make: Callable[[bool], DecisionModel]) -> None:
    assert make(True).decide(STATE, {}) == {}


@pytest.mark.integration
def test_the_real_jev_api_follows_the_contract() -> None:
    key = os.environ.get("JEV_DECISION_MODEL_KEY")
    if not key:
        pytest.skip("JEV_DECISION_MODEL_KEY is not set")
    decisions = JevDecisionModel(key).decide(STATE, QUESTIONS)

    assert decisions["category"].value == "cuda_oom"
    assert decisions["investigate"].value is True
