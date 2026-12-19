"""A local model served by Ollama, e.g. on the GPU workstation over the LAN."""

import time
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import closing
from typing import Any, cast

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama

from gpuops.llm.base import LlmProvider


class OllamaProvider(LlmProvider):
    """Chat models from an Ollama server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0,
        timeout_s: float = 120,
        keep_alive: str = "30m",
        max_output_tokens: int = 4096,
        think: bool | None = False,
        clock: Callable[[], float] = time.monotonic,
        transport: httpx.BaseTransport | None = None,  # tests serve the model from memory
    ) -> None:
        # one model, so one HTTP client whose connections are reused. keep_alive keeps the model loaded between
        # investigations; timeout_s bounds each request (it includes loading the model after a quiet spell).
        self._timeout_s = timeout_s
        self._settings: dict[str, Any] = {
            "base_url": base_url,
            "model": model,
            "temperature": temperature,
            "keep_alive": keep_alive,
            "num_predict": max_output_tokens,
            "reasoning": think,
            "clock": clock,
        }
        self._client_kwargs: dict[str, Any] = {"transport": transport} if transport else {}
        self._model = self._build(timeout_s)

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None or timeout_s >= self._timeout_s:
            return self._model
        return self._build(timeout_s)  # the Ollama client takes its timeout only when it is made

    def _build(self, timeout_s: float) -> "_Ollama":
        kwargs = self._client_kwargs | {"timeout": timeout_s}
        return _Ollama(**self._settings, deadline_s=timeout_s, client_kwargs=kwargs)


class _Ollama(ChatOllama):
    """Ollama always streams, and the HTTP timeout only bounds the wait for the next token: a model that keeps
    talking would never time out. This one stops reading, and so closes the request, once deadline_s has passed."""

    deadline_s: float
    clock: Callable[[], float] = time.monotonic

    def _create_chat_stream(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any
    ) -> Iterator[Mapping[str, Any] | str]:
        end = self.clock() + self.deadline_s
        # closing: leaving early closes the HTTP response, which tells Ollama to stop generating
        stream = cast(Generator[Mapping[str, Any] | str], super()._create_chat_stream(messages, stop, **kwargs))
        with closing(stream) as parts:
            for part in parts:
                if self.clock() > end:
                    raise TimeoutError(f"Ollama answer still streaming after {self.deadline_s} s")
                yield part
