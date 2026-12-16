"""The rule drafter: plain language in, a valid RuleDraft out, or a refusal."""

from typing import Any

import pytest

from gpuops.monitoring.drafter import InvalidRuleDraft, RuleDrafter
from tests.fakes import FakeLlm

ASK = "Tell me when the GPU stays above 85 C for two minutes"


def answer(metric: str = "gpu_temperature_c") -> dict[str, Any]:
    return {
        "name": "GPU running hot",
        "conditions": [{"metric": metric, "op": ">", "threshold": 85, "for_s": 120}],
        "severity": "warning",
        "action": "notify",
    }


def test_a_valid_answer_becomes_a_draft_in_one_call() -> None:
    llm = FakeLlm(answers=[answer()])

    draft = RuleDrafter(llm).draft(ASK)

    assert draft.name == "GPU running hot"
    assert [(c.metric, c.op, c.threshold, c.for_s) for c in draft.conditions] == [("gpu_temperature_c", ">", 85, 120)]
    assert llm.calls == 1


@pytest.mark.parametrize("answers", [[answer(metric="gpu_vibes")], []], ids=["unknown metric", "no answer"])
def test_an_answer_that_does_not_validate_is_refused(answers: list[dict[str, Any]]) -> None:
    with pytest.raises(InvalidRuleDraft):
        RuleDrafter(FakeLlm(answers=answers)).draft(ASK)
