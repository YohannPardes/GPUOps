"""The LlmProvider contract: a chat model that can bind tools and give structured output. Building one needs no
network; talking to a real model is opt-in under the `integration` marker."""

import itertools
import json
import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from pydantic import BaseModel

from gpuops.config import LlmConfig
from gpuops.container import llm_from_env
from gpuops.llm.anthropic import AnthropicProvider
from gpuops.llm.base import LlmProvider
from gpuops.llm.fallback import FallbackLlm
from gpuops.llm.metering import MeteredLlm, TokenLedger
from gpuops.llm.ollama import OllamaProvider
from gpuops.llm.openai_compat import OpenAICompatProvider
from tests.fakes import FakeLlm


class Verdict(BaseModel):
    healthy: bool


@tool
def get_fleet_status() -> str:
    """The fleet's status."""
    return "all good"


PROVIDERS: dict[str, Callable[[], LlmProvider]] = {
    "ollama": lambda: OllamaProvider("http://localhost:11434", "qwen3:8b"),
    "hosted": lambda: OpenAICompatProvider("gpt-5-mini", api_key="test-key"),
    "claude": lambda: AnthropicProvider(api_key="test-key"),
    "fake": lambda: FakeLlm(),
    "chain": lambda: FallbackLlm([AnthropicProvider(api_key="k"), OllamaProvider("http://localhost:11434", "q")]),
}


@pytest.fixture(params=list(PROVIDERS))
def provider(request: pytest.FixtureRequest) -> LlmProvider:
    return PROVIDERS[request.param]()


def test_the_chat_model_binds_tools_and_gives_structured_output(provider: LlmProvider) -> None:
    model = provider.chat_model()

    assert isinstance(model, BaseChatModel)
    model.bind_tools([get_fleet_status])
    model.with_structured_output(Verdict)


def test_the_provider_reuses_one_chat_model(provider: LlmProvider) -> None:
    assert provider.chat_model() is provider.chat_model()  # one HTTP client, so connections are reused


@pytest.mark.parametrize(
    ("provider", "timeout"),
    [
        (lambda: OllamaProvider("http://localhost:11434", "q", timeout_s=7), lambda m: m.client_kwargs["timeout"]),
        (lambda: OpenAICompatProvider("gpt-5-mini", api_key="k", timeout_s=7), lambda m: m.request_timeout),
        (lambda: AnthropicProvider(api_key="k", timeout_s=7), lambda m: m.default_request_timeout),
    ],
    ids=["ollama", "hosted", "claude"],
)
def test_a_request_never_waits_past_the_providers_timeout(provider: Callable[[], LlmProvider], timeout: Any) -> None:
    assert timeout(provider().chat_model()) == 7


@pytest.mark.parametrize(
    ("provider", "cap"),
    [
        (lambda: OllamaProvider("http://localhost:11434", "q", max_output_tokens=7), lambda m: m.num_predict),
        (lambda: OpenAICompatProvider("gpt-5-mini", api_key="k", max_output_tokens=7), lambda m: m.max_tokens),
        (lambda: AnthropicProvider(api_key="k", max_output_tokens=7), lambda m: m.max_tokens),
    ],
    ids=["ollama", "hosted", "claude"],
)
def test_an_answer_never_runs_past_the_output_cap(provider: Callable[[], LlmProvider], cap: Any) -> None:
    llm = provider()
    assert cap(llm.chat_model()) == 7
    assert cap(llm.chat_model(timeout_s=3)) == 7  # a shorter timeout keeps the cap


@pytest.mark.parametrize("think", [False, True, None])
def test_ollama_thinks_only_when_asked(think: bool | None) -> None:
    model: Any = OllamaProvider("http://localhost:11434", "qwen3:8b", think=think).chat_model()
    assert model.reasoning is think


def endless_answer(served: list[int]) -> httpx.MockTransport:
    """An Ollama server whose model never stops: one token per line, forever."""

    def lines() -> Iterator[bytes]:
        for n in itertools.count():
            served.append(n)
            part = {"model": "q", "created_at": "2026-12-19T00:00:00Z", "done": False}
            yield (json.dumps(part | {"message": {"role": "assistant", "content": "a"}}) + "\n").encode()

    return httpx.MockTransport(lambda request: httpx.Response(200, content=lines()))


@pytest.mark.parametrize("timeout_s", [None, 3])
def test_a_streamed_answer_stops_at_the_timeout_even_while_tokens_keep_coming(timeout_s: float | None) -> None:
    served: list[int] = []
    seconds = itertools.count()  # each look at the clock is one second later
    llm = OllamaProvider(
        "http://localhost:11434", "q", timeout_s=5, clock=lambda: next(seconds), transport=endless_answer(served)
    )
    with pytest.raises(TimeoutError):
        llm.chat_model(timeout_s).invoke("status?")
    assert len(served) <= (timeout_s or 5) + 2  # it stopped reading the stream


CLAUDE = {"ANTHROPIC_API_KEY": "k"}
OLLAMA = {"OLLAMA_URL": "http://pc:11434", "OLLAMA_MODEL": "qwen3:8b"}
OPENAI = {"LLM_MODEL": "gpt-5-mini", "LLM_API_KEY": "k"}


@pytest.mark.parametrize(
    ("provider", "timeout"),
    [
        (OllamaProvider("http://localhost:11434", "qwen3:8b", timeout_s=7), lambda m: m._client._client.timeout.read),
        (OpenAICompatProvider("gpt-5-mini", api_key="k", timeout_s=7), lambda m: m.root_client.timeout),
        (AnthropicProvider(api_key="k", timeout_s=7), lambda m: m._client.timeout),
    ],
    ids=["ollama", "hosted", "claude"],
)
def test_a_caller_can_ask_for_a_shorter_timeout_but_never_a_longer_one(provider: LlmProvider, timeout: Any) -> None:
    assert timeout(provider.chat_model()) == 7  # the shared model is already in use
    assert timeout(provider.chat_model(timeout_s=3)) == 3
    assert timeout(provider.chat_model(timeout_s=60)) == 7
    assert timeout(provider.chat_model()) == 7  # the shared model is left as it was


@pytest.mark.parametrize(
    ("env", "kind"),
    [(CLAUDE, AnthropicProvider), (OLLAMA, OllamaProvider), (OPENAI, OpenAICompatProvider)],
    ids=["claude", "ollama", "openai-compatible"],
)
def test_one_configured_llm_is_used_on_its_own(env: dict[str, str], kind: type[LlmProvider]) -> None:
    assert isinstance(llm_from_env(env), kind)


@pytest.mark.parametrize(
    ("env", "cap"), [(CLAUDE, lambda m: m.max_tokens), (OLLAMA, lambda m: m.num_predict)], ids=["claude", "ollama"]
)
def test_configured_llms_get_the_configured_output_cap(env: dict[str, str], cap: Any) -> None:
    assert cap(llm_from_env(env, LlmConfig(max_output_tokens=7)).chat_model()) == 7


def test_configured_llms_coexist_as_one_chain() -> None:
    llm = llm_from_env(CLAUDE | OLLAMA)
    assert isinstance(llm, FallbackLlm)
    assert isinstance(llm.chat_model(), BaseChatModel)


def test_no_configured_llm_is_refused() -> None:
    with pytest.raises(ValueError):
        llm_from_env({})


SAYS = [{"healthy": True}]


def chain_over_a_down_provider() -> tuple[FallbackLlm, FakeLlm]:
    backup = FakeLlm(answers=SAYS, tokens_per_call=10)
    return FallbackLlm([FakeLlm(down=True), backup]), backup


def test_a_plain_call_goes_to_the_next_provider_when_one_is_down() -> None:
    chain, backup = chain_over_a_down_provider()
    chain.chat_model().invoke("status?")
    assert backup.calls == 1


def test_a_call_with_tools_goes_to_the_next_provider_when_one_is_down() -> None:
    chain, backup = chain_over_a_down_provider()
    chain.chat_model().bind_tools([get_fleet_status]).invoke("status?")
    assert backup.calls == 1


def test_a_structured_call_goes_to_the_next_provider_when_one_is_down() -> None:
    chain, _ = chain_over_a_down_provider()
    assert chain.chat_model().with_structured_output(Verdict).invoke("healthy?") == Verdict(healthy=True)


def test_the_first_provider_that_answers_is_the_only_one_called() -> None:
    first, second = FakeLlm(answers=SAYS), FakeLlm(answers=SAYS)
    FallbackLlm([first, second]).chat_model().bind_tools([get_fleet_status]).invoke("status?")
    assert (first.calls, second.calls) == (1, 0)


def test_the_chain_asks_every_provider_for_the_callers_timeout() -> None:
    first, second = FakeLlm(answers=SAYS), FakeLlm(answers=SAYS)
    FallbackLlm([first, second]).chat_model(timeout_s=3)
    assert (first.timeouts[-1], second.timeouts[-1]) == (3, 3)


def test_the_chain_fails_when_every_provider_does() -> None:
    with pytest.raises(Exception):  # noqa: B017 - whatever the last provider raised
        FallbackLlm([FakeLlm(down=True), FakeLlm(down=True)]).chat_model().invoke("status?")


@pytest.mark.parametrize("call", ["plain", "tools", "structured"])
def test_the_daily_cap_counts_what_the_answering_provider_spent(call: str) -> None:
    chain, _ = chain_over_a_down_provider()
    ledger = TokenLedger(1_000, lambda: datetime(2026, 12, 19, tzinfo=UTC))
    model = MeteredLlm(chain, ledger).chat_model()
    calls: dict[str, Callable[[], object]] = {
        "plain": lambda: model.invoke("status?"),
        "tools": lambda: model.bind_tools([get_fleet_status]).invoke("status?"),
        "structured": lambda: model.with_structured_output(Verdict).invoke("healthy?"),
    }
    calls[call]()
    assert ledger.remaining() < 1_000


@pytest.mark.integration
def test_the_configured_llm_answers_in_the_requested_shape() -> None:
    try:
        llm = llm_from_env(os.environ)
    except ValueError:
        pytest.skip("no LLM is configured")
    verdict = llm.chat_model().with_structured_output(Verdict).invoke("Is 2 + 2 = 4? healthy=yes")

    assert isinstance(verdict, Verdict)
