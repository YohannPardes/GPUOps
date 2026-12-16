"""The bounded tool loop: the model calls tools until it stops or a limit is reached, then concludes once."""

from datetime import timedelta
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from gpuops.agent.loop import TokenLedger, ToolLoop, Trace
from gpuops.domain.agent import Budget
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

    return [read_sensor, same_answer, broken, slow]


def run(
    llm: FakeLlm, budget: Budget = BUDGET, ledger: TokenLedger | None = None, clock: FakeClock | None = None
) -> tuple[Verdict | None, Trace]:
    clock = clock or FakeClock()
    loop = ToolLoop(llm, ledger or TokenLedger(1_000_000, clock), clock, stall_after_calls=STALL)
    trace = Trace()
    messages: list[BaseMessage] = [HumanMessage("Is the sensor healthy?")]
    return loop.run(messages, make_tools(clock), budget, Verdict, trace), trace


def script(*names: str) -> list[tuple[str, dict[str, Any]]]:
    return [(name, {}) for name in names]


def test_the_model_calls_tools_then_concludes() -> None:
    verdict, trace = run(FakeLlm(answers=[{"healthy": True}], script=script("read_sensor", "read_sensor")))

    assert verdict == Verdict(healthy=True)
    assert trace.tools_called == {"read_sensor"}
    assert trace.exhausted is False


def test_a_model_that_cannot_conclude_gives_none() -> None:
    verdict, _ = run(FakeLlm(answers=[{"unrelated": 1}]))

    assert verdict is None


def test_a_tool_that_fails_is_not_recorded_as_called() -> None:
    _, trace = run(FakeLlm(answers=[{"healthy": True}], script=script("broken", "read_sensor")))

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
    assert llm.calls <= STALL + 2  # the first new answer, the stalled calls, and the conclusion


def test_the_run_stops_when_its_time_is_up() -> None:
    llm = FakeLlm(script=script(*["slow"] * 10))

    _, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100, "timeout_s": 30}))

    assert trace.exhausted is True
    assert llm.calls <= 2 + 1  # two 20 s calls pass 30 s, then the conclusion


def test_the_run_stops_when_its_tokens_are_spent() -> None:
    llm = FakeLlm(script=script(*["read_sensor"] * 10), tokens_per_call=400)

    _, trace = run(llm, budget=BUDGET.model_copy(update={"max_tool_calls": 100, "max_tokens": 1_000}))

    assert trace.exhausted is True
    assert llm.calls <= 3 + 1  # three replies pass 1 000 tokens, then the conclusion


def test_every_run_spends_from_the_daily_cap() -> None:
    clock = FakeClock()
    ledger = TokenLedger(1_000, clock)

    run(FakeLlm(script=script(*["read_sensor"] * 10), tokens_per_call=400), ledger=ledger, clock=clock)

    assert ledger.exhausted()


def test_the_daily_cap_starts_again_the_next_day() -> None:
    clock = FakeClock()
    ledger = TokenLedger(1_000, clock)
    ledger.spend(1_000)
    assert ledger.exhausted()

    clock.advance(timedelta(days=1).total_seconds())

    assert not ledger.exhausted()


def test_the_daily_cap_is_not_reached_until_it_is_spent() -> None:
    ledger = TokenLedger(1_000, FakeClock())
    ledger.spend(999)

    assert not ledger.exhausted()
