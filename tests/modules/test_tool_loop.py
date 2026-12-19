"""The bounded tool loop: the model calls tools until it stops or a limit is reached, then concludes once."""

from typing import Any

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from gpuops.agent.loop import MAX_TOOL_OUTPUT_CHARS, AgentUnavailable, ToolLoop, Trace
from gpuops.domain.agent import Budget
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import MeteredLlm, TokenLedger
from tests.fakes import FakeClock, FakeLlm

BUDGET = Budget(max_tool_calls=4, timeout_s=30, max_tokens=1_000)
STALL = 3


class Verdict(BaseModel):
    healthy: bool


def make_tools(clock: FakeClock) -> list[BaseTool]:
    readings = iter(range(1_000))

    @tool
    def read_sensor() -> str:
        """A new reading every call."""
        return f"reading {next(readings)}"

    @tool
    def same_answer() -> str:
        """Always the same thing."""
        return "nothing new"

    @tool
    def broken() -> str:
        """Always fails."""
        raise RuntimeError("the sensor is unplugged")

    @tool
    def slow() -> str:
        """Takes 20 seconds."""
        clock.advance(20)
        return f"slow reading {next(readings)}"

    @tool
    def lookup(key: int) -> str:
        """Looks a key up; nothing is ever found."""
        return "not found"

    @tool
    def dump() -> str:
        """A very long output."""
        return "x" * (10 * MAX_TOOL_OUTPUT_CHARS)

    return [read_sensor, same_answer, broken, slow, lookup, dump]


def run(
    llm: LlmProvider,
    budget: Budget = BUDGET,
    ledger: TokenLedger | None = None,
    clock: FakeClock | None = None,
    messages: list[BaseMessage] | None = None,
) -> tuple[Verdict | None, Trace]:
    clock = clock or FakeClock()
    loop = ToolLoop(llm, ledger or TokenLedger(1_000_000, clock), clock, stall_after_calls=STALL)
    trace = Trace()
    messages = messages if messages is not None else [HumanMessage("Is the sensor healthy?")]
    return loop.run(messages, make_tools(clock), budget, Verdict, trace), trace


def script(*names: str) -> list[tuple[str, dict[str, Any]]]:
    return [(name, {}) for name in names]


def lookups(n: int) -> list[tuple[str, dict[str, Any]]]:
    """n calls that each ask something new, though the answer never changes."""
    return [("lookup", {"key": k}) for k in range(n)]


def test_the_model_calls_tools_then_concludes() -> None:
    verdict, trace = run(FakeLlm(answers=[{"healthy": True}], script=script("read_sensor", "read_sensor")))

    assert verdict == Verdict(healthy=True)
    assert trace.tools_called == {"read_sensor"}
    assert trace.exhausted is False


def test_a_model_that_cannot_conclude_gives_none() -> None:
    verdict, _ = run(FakeLlm(answers=[{"unrelated": 1}]))

    assert verdict is None


def test_a_tool_that_fails_or_does_not_exist_is_not_recorded_as_called() -> None:
    _, trace = run(FakeLlm(answers=[{"healthy": True}], script=script("broken", "no_such_tool", "read_sensor")))

    assert trace.tools_called == {"read_sensor"}


def test_the_tool_call_budget_stops_the_run_with_one_last_call_to_conclude() -> None:
    llm = FakeLlm(answers=[{"healthy": False}], script=script(*["read_sensor"] * 10))

    verdict, trace = run(llm)

    assert trace.exhausted is True
    assert verdict == Verdict(healthy=False)
    assert llm.calls == BUDGET.max_tool_calls + 1


def test_calls_that_add_nothing_new_stall_the_run() -> None:
    llm = FakeLlm(script=script(*["same_answer"] * 10))

    _, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100}))

    assert trace.exhausted is True
    assert llm.calls == STALL + 2  # the first call, the repeated ones, and the conclusion


def test_asking_something_new_is_not_a_stall_even_if_the_answer_is_the_same() -> None:
    llm = FakeLlm(answers=[{"healthy": True}], script=lookups(6))

    verdict, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100}))

    assert trace.exhausted is False
    assert verdict == Verdict(healthy=True)
    assert llm.calls == 6 + 2  # six lookups, the reply that stops, and the conclusion


def test_the_run_stops_when_its_time_is_up() -> None:
    llm = FakeLlm(script=script(*["slow"] * 10))

    _, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100, "timeout_s": 30}))

    assert trace.exhausted is True
    assert llm.calls == 2 + 1  # two 20 s calls pass 30 s, then the conclusion


def test_no_model_call_may_wait_past_the_time_left_in_the_run() -> None:
    llm = FakeLlm(answers=[{"healthy": True}], script=script("slow"))

    run(llm, budget=BUDGET.model_copy(update={"timeout_s": 30}))

    *loop, conclusion = llm.timeouts
    assert loop == [30, 10]  # 20 s went to the slow tool
    assert conclusion is not None and 0 < conclusion


def test_a_run_whose_time_is_up_still_gets_time_to_conclude() -> None:
    llm = FakeLlm(answers=[{"healthy": True}], script=script(*["slow"] * 10))

    verdict, _ = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100, "timeout_s": 30}))

    assert verdict == Verdict(healthy=True)
    assert all(t is not None and t > 0 for t in llm.timeouts)


def test_the_run_stops_when_its_tokens_are_spent() -> None:
    llm = FakeLlm(script=lookups(10), tokens_per_call=400)

    _, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100, "max_tokens": 1_000}))

    assert trace.exhausted is True
    assert llm.calls == 3 + 1  # three replies pass 1 000 tokens, then the conclusion


def test_a_run_stops_once_the_shared_daily_cap_is_spent() -> None:
    clock = FakeClock()
    ledger = TokenLedger(1_000, clock)
    llm = FakeLlm(script=script(*["read_sensor"] * 10), tokens_per_call=400)

    _, trace = run(MeteredLlm(llm, ledger), ledger=ledger, clock=clock)

    assert trace.exhausted is True
    assert ledger.exhausted()
    assert llm.calls <= 3 + 1  # three replies spend the cap, then the conclusion


def test_a_provider_that_fails_makes_the_agent_unavailable() -> None:
    with pytest.raises(AgentUnavailable):
        run(FakeLlm(answers=[{"healthy": True}], down=True))


def test_the_model_sees_only_the_start_of_a_very_long_tool_output() -> None:
    llm = FakeLlm(answers=[{"healthy": True}], script=script("dump"))

    run(llm)

    outputs = [m.content for m in llm.last_prompt if isinstance(m, ToolMessage)]
    assert outputs and all(len(o) <= MAX_TOOL_OUTPUT_CHARS + 100 for o in outputs)


def test_the_callers_messages_are_left_unchanged() -> None:
    messages: list[BaseMessage] = [HumanMessage("Is the sensor healthy?")]

    run(FakeLlm(answers=[{"healthy": True}], script=script("read_sensor")), messages=messages)

    assert [m.content for m in messages] == ["Is the sensor healthy?"]
