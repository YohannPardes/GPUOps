"""The DecisionModel contract. Jev runs against a local fake of its documented HTTP API (the real one under the
`integration` marker, with JEV_DECISION_MODEL_KEY); the LLM answerer runs on FakeLlm (Ollama is the same class
with another provider); a fallback chain must pass the same contract."""

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.decisions.fallback import FallbackDecisions
from gpuops.decisions.jev import JevDecisionModel
from gpuops.decisions.llm import LlmDecisionModel
from gpuops.decisions.rules import RuleDecisions
from gpuops.domain.decisions import Choice, Decision, Question, Score, YesNo
from tests.fakes import FakeLlm, UnavailableDecisions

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
    """Answers like Jev's API (POST /v1/systemone in api.typesafe.ai/openapi.json, as TypeSafe's typesafe-sdk
    0.7.6 generates it): noul, choice and score answers for whatever is asked. A request off that schema gets a 422."""
    body = json.loads(request.content)
    if request.headers.get("Authorization") != "Bearer test-key" or not isinstance(body.get("model"), str):
        return httpx.Response(401 if "Authorization" not in request.headers else 422)
    asked = body["questions"]
    answers: dict[str, Any] = {}
    for key, q in asked.items():
        if set(q) - {"type", "instructions", "criteria"}:
            return httpx.Response(422)  # the API forbids extra fields
        if q["type"] == "choice" and not isinstance(q.get("criteria"), dict):
            return httpx.Response(422)
        if q["type"] == "score" and not (isinstance(q.get("criteria"), list) and q["criteria"]):
            return httpx.Response(422)  # a score's levels are its "criteria", lowest first
        if q["type"] == "noul":
            answers[key] = {"type": "noul", "noul": 0.9}
        elif q["type"] == "choice":
            options = list(q["criteria"])
            probabilities = {o: (0.8 if i == 0 else 0.2 / (len(options) - 1)) for i, o in enumerate(options)}
            answers[key] = {"type": "choice", "choice": options[0], "confidence": 0.8, "probabilities": probabilities}
        else:
            levels = {str(i): level for i, level in enumerate(q["criteria"])}
            answers[key] = {
                "type": "score",
                "score": 1.7,
                "confidence": 0.6,
                "legend": levels,
                "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
            }
    usage = {"input_tokens": 120, "output_tokens": 12}
    return httpx.Response(200, json={"model": "jev-1.13", "answers": answers, "usage": usage})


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


def fallback(healthy: bool) -> DecisionModel:
    """A chain whose first model is down."""
    return FallbackDecisions([UnavailableDecisions(), jev(healthy)])


def real_jev(healthy: bool) -> DecisionModel:
    """Jev itself, with JEV_DECISION_MODEL_KEY; unhealthy is a key it refuses."""
    key = os.environ.get("JEV_DECISION_MODEL_KEY")
    if not key:
        pytest.skip("JEV_DECISION_MODEL_KEY is not set")
    return JevDecisionModel(key if healthy else "not-a-key")


@pytest.fixture(
    params=[jev, llm, fallback, pytest.param(real_jev, marks=pytest.mark.integration)],
    ids=["jev", "llm", "fallback", "real-jev"],
)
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


@pytest.mark.parametrize(
    "answers",
    [
        {"investigate": {"value": True, "confidence": 0.9}},  # a question left unanswered
        {
            "investigate": {"value": True, "confidence": 0.9},
            "category": {"value": "not-an-option", "confidence": 0.8},
            "severity": {"value": 2.0, "confidence": 0.7},
        },
        {
            "investigate": {"value": True, "confidence": 0.9},
            "category": {"value": "cuda_oom", "confidence": 0.8},
            "severity": {"value": 7.0, "confidence": 0.7},  # past the last level
        },
    ],
    ids=["missing", "not-an-option", "out-of-range"],
)
def test_llm_answers_that_do_not_fit_the_questions_are_unavailable(answers: dict[str, Any]) -> None:
    with pytest.raises(DecisionUnavailable):
        LlmDecisionModel(FakeLlm(answers=[{"answers": answers}])).decide(STATE, QUESTIONS)


def test_a_jev_choice_outside_the_options_is_unavailable() -> None:
    def off_menu(request: httpx.Request) -> httpx.Response:
        response = json.loads(jev_server(request).content)
        response["answers"]["category"]["choice"] = "not-an-option"
        return httpx.Response(200, json=response)

    model = JevDecisionModel("test-key", client=httpx.Client(transport=httpx.MockTransport(off_menu)))

    with pytest.raises(DecisionUnavailable):
        model.decide(STATE, QUESTIONS)


# --- hard-coded answers ---


WITH_DEFAULTS: dict[str, Question] = {
    "investigate": YesNo(instructions="?", default=True),
    "category": Choice(instructions="?", options={"a": "A", "b": "B"}, default="b"),
    "severity": Score(instructions="?", levels=["low", "high"], default=1.0),
}


def test_rules_answer_with_the_defaults_at_full_confidence() -> None:
    decisions = RuleDecisions().decide(STATE, WITH_DEFAULTS)

    assert {k: d.value for k, d in decisions.items()} == {"investigate": True, "category": "b", "severity": 1.0}
    assert all(d.confidence == 1 for d in decisions.values())


def test_rules_without_a_default_are_unavailable() -> None:
    with pytest.raises(DecisionUnavailable):
        RuleDecisions().decide(STATE, QUESTIONS)  # QUESTIONS have no defaults


# --- fallback order ---


class Counting(DecisionModel):
    def __init__(self, model: DecisionModel) -> None:
        self.model, self.calls = model, 0

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        self.calls += 1
        return self.model.decide(state, questions)


def test_the_first_model_that_answers_wins_and_the_rest_are_not_asked() -> None:
    down, first, second = Counting(UnavailableDecisions()), Counting(RuleDecisions()), Counting(RuleDecisions())

    FallbackDecisions([down, first, second]).decide(STATE, WITH_DEFAULTS)

    assert (down.calls, first.calls, second.calls) == (1, 1, 0)


def test_hard_coded_answers_close_a_chain_when_every_model_is_down() -> None:
    chain = FallbackDecisions([UnavailableDecisions(), UnavailableDecisions(), RuleDecisions()])

    assert chain.decide(STATE, WITH_DEFAULTS)["investigate"].value is True


def test_a_chain_where_nothing_answers_is_unavailable() -> None:
    with pytest.raises(DecisionUnavailable):
        FallbackDecisions([UnavailableDecisions(), RuleDecisions()]).decide(STATE, QUESTIONS)


@pytest.mark.integration
def test_the_real_jev_reads_an_out_of_memory_failure() -> None:
    decisions = real_jev(True).decide(STATE, QUESTIONS)

    assert decisions["category"].value == "cuda_oom"
    assert decisions["investigate"].value is True
