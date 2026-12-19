"""The token ledger and the metered provider: every kind of call spends, and the cap resets each day."""

from datetime import UTC, datetime
from threading import Thread

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from gpuops.llm.metering import MeteredLlm, TokenLedger
from tests.fakes import FakeClock, FakeLlm

TOKENS = 7


class Verdict(BaseModel):
    ok: bool


@tool
def ping() -> str:
    """Says pong."""
    return "pong"


def metered(**llm: object) -> tuple[MeteredLlm, TokenLedger]:
    ledger = TokenLedger(1_000, FakeClock())
    return MeteredLlm(FakeLlm(tokens_per_call=TOKENS, **llm), ledger), ledger  # type: ignore[arg-type]


def test_a_plain_call_and_a_call_with_tools_spend_what_the_model_reports() -> None:
    llm, ledger = metered()
    llm.chat_model().invoke([HumanMessage("hi")])
    llm.chat_model().bind_tools([ping]).invoke([HumanMessage("hi")])

    assert spent(ledger) == 2 * TOKENS


def test_the_timeout_asked_for_reaches_the_provider() -> None:
    inner = FakeLlm()
    MeteredLlm(inner, TokenLedger(1_000, FakeClock())).chat_model(timeout_s=12)

    assert inner.timeouts == [12]


def test_the_cap_is_reached_then_resets_the_next_day() -> None:
    clock = FakeClock(datetime(2026, 12, 14, 23, 0, tzinfo=UTC))
    ledger = TokenLedger(10, clock)
    ledger.spend(10)
    assert ledger.exhausted()

    clock.advance(3600)
    assert not ledger.exhausted()


def test_spending_from_many_threads_loses_nothing() -> None:
    ledger = TokenLedger(1_000_000, FakeClock())

    def spend_many() -> None:
        for _ in range(1_000):
            ledger.spend(1)

    threads = [Thread(target=spend_many) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert spent(ledger) == 8_000


def test_two_providers_on_one_ledger_share_the_cap() -> None:
    ledger = TokenLedger(2 * TOKENS, FakeClock())
    agent_llm = MeteredLlm(FakeLlm(tokens_per_call=TOKENS), ledger)
    decisions_llm = MeteredLlm(FakeLlm(tokens_per_call=TOKENS), ledger)
    agent_llm.chat_model().invoke([HumanMessage("hi")])
    assert not ledger.exhausted()
    decisions_llm.chat_model().invoke([HumanMessage("hi")])
    assert ledger.exhausted()


def spent(ledger: TokenLedger) -> int:
    return ledger.daily_tokens - ledger.remaining()


def test_a_structured_call_spends_too() -> None:
    llm, ledger = metered(answers=[{"ok": True}])
    llm.chat_model().with_structured_output(Verdict, include_raw=True).invoke([HumanMessage("ok?")])

    assert spent(ledger) == TOKENS
