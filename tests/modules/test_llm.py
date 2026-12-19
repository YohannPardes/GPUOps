"""The LlmProvider contract: a chat model that can bind tools and give structured output. Building one needs no
network; talking to a real model is opt-in under the `integration` marker."""

import os
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from pydantic import BaseModel

from gpuops.container import llm_from_env
from gpuops.llm.base import LlmProvider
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
    "fake": lambda: FakeLlm(),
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
        (OllamaProvider("http://localhost:11434", "qwen3:8b", timeout_s=7), lambda m: m.client_kwargs["timeout"]),
        (OpenAICompatProvider("gpt-5-mini", api_key="k", timeout_s=7), lambda m: m.request_timeout),
    ],
    ids=["ollama", "hosted"],
)
def test_a_request_never_waits_past_the_providers_timeout(provider: LlmProvider, timeout: Any) -> None:
    assert timeout(provider.chat_model()) == 7


@pytest.mark.parametrize(
    ("provider", "timeout"),
    [
        (OllamaProvider("http://localhost:11434", "qwen3:8b", timeout_s=7), lambda m: m._client._client.timeout.read),
        (OpenAICompatProvider("gpt-5-mini", api_key="k", timeout_s=7), lambda m: m.root_client.timeout),
    ],
    ids=["ollama", "hosted"],
)
def test_a_caller_can_ask_for_a_shorter_timeout_but_never_a_longer_one(provider: LlmProvider, timeout: Any) -> None:
    assert timeout(provider.chat_model(timeout_s=3)) == 3
    assert timeout(provider.chat_model(timeout_s=60)) == 7
    assert timeout(provider.chat_model()) == 7  # the shared model is left as it was


@pytest.mark.parametrize(
    ("env", "kind"),
    [
        ({"LLM_PROVIDER": "ollama", "OLLAMA_URL": "http://pc:11434", "OLLAMA_MODEL": "qwen3:8b"}, OllamaProvider),
        ({"LLM_PROVIDER": "hosted", "LLM_MODEL": "gpt-5-mini", "LLM_API_KEY": "k"}, OpenAICompatProvider),
        ({"LLM_MODEL": "gpt-5-mini", "LLM_API_KEY": "k"}, OpenAICompatProvider),  # hosted by default
    ],
)
def test_one_variable_switches_the_llm(env: dict[str, str], kind: type[LlmProvider]) -> None:
    assert isinstance(llm_from_env(env), kind)


def test_an_unknown_llm_provider_is_refused() -> None:
    with pytest.raises(ValueError):
        llm_from_env({"LLM_PROVIDER": "carrier-pigeon"})


@pytest.mark.integration
def test_the_configured_llm_answers_in_the_requested_shape() -> None:
    if "LLM_PROVIDER" not in os.environ:
        pytest.skip("LLM_PROVIDER is not set")
    verdict = llm_from_env(os.environ).chat_model().with_structured_output(Verdict).invoke("Is 2 + 2 = 4? healthy=yes")

    assert isinstance(verdict, Verdict)
