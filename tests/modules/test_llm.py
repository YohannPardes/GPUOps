"""The LlmProvider contract: a chat model that can bind tools and give structured output. Building one needs no
network; talking to a real model is opt-in under the `integration` marker."""

import itertools
import json
import os
import subprocess
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any, cast

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from gpuops.config import LlmConfig
from gpuops.container import llm_from_env
from gpuops.llm.anthropic import AnthropicProvider
from gpuops.llm.base import LlmProvider
from gpuops.llm.claude_code import ClaudeCodeProvider
from gpuops.llm.fallback import FallbackLlm
from gpuops.llm.logged import LoggedLlm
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
    "claude-code": lambda: ClaudeCodeProvider(run=lambda args, stdin, timeout: "{}"),
    "fake": lambda: FakeLlm(),
    "logged": lambda: LoggedLlm("fake", FakeLlm()),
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


class FakeCli:
    """Answers in place of `claude -p`: `answer` is the structured output when the call carries a JSON schema,
    `text` the reply otherwise. `error` makes the CLI report a failure. `calls` holds (args, stdin, timeout)."""

    def __init__(self, text: str = "", answer: Any = None, error: str | None = None) -> None:
        self.text, self.answer, self.error = text, answer, error
        self.calls: list[tuple[list[str], str, float]] = []

    def __call__(self, args: list[str], stdin: str, timeout: float) -> str:
        self.calls.append((args, stdin, timeout))
        out: dict[str, Any] = {"type": "result", "is_error": self.error is not None, "result": self.error or self.text}
        if "--json-schema" in args and self.error is None:
            out["structured_output"] = self.answer
        out["usage"] = {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3}
        return json.dumps(out)

    def schema(self) -> dict[str, Any]:
        args = self.calls[-1][0]
        return cast(dict[str, Any], json.loads(args[args.index("--json-schema") + 1]))


def test_claude_code_answers_a_plain_call_and_reports_its_tokens() -> None:
    cli = FakeCli(text="all good")
    reply = ClaudeCodeProvider(run=cli).chat_model().invoke([SystemMessage("You run GPUs."), HumanMessage("status?")])

    assert isinstance(reply, AIMessage)
    assert reply.content == "all good"
    assert reply.usage_metadata is not None and reply.usage_metadata["total_tokens"] == 18
    assert "You run GPUs." in cli.calls[-1][1] and "status?" in cli.calls[-1][1]


def test_claude_code_calls_the_tools_it_was_given() -> None:
    cli = FakeCli(answer={"text": "", "tool_calls": [{"name": "get_fleet_status", "args": {}}]})
    reply = ClaudeCodeProvider(run=cli).chat_model().bind_tools([get_fleet_status]).invoke("status?")

    assert isinstance(reply, AIMessage)
    assert [(c["name"], c["args"]) for c in reply.tool_calls] == [("get_fleet_status", {})]
    assert reply.tool_calls[0]["id"]
    assert "get_fleet_status" in json.dumps(cli.schema()) and "The fleet's status." in cli.calls[-1][1]


def test_claude_code_is_told_to_request_tools_in_its_answer_not_to_call_them_itself() -> None:
    # Regression: told only "Tools you may call", Sonnet called them as its own tools, got "No such tool
    # available" from the CLI, and gave up with "insufficient evidence".
    cli = FakeCli(answer={"text": "", "tool_calls": []})
    ClaudeCodeProvider(run=cli).chat_model().bind_tools([get_fleet_status]).invoke("status?")

    args, stdin, _ = cli.calls[-1]
    system = args[args.index("--system-prompt") + 1]
    for text in (system, stdin):
        assert "tool_calls" in text and "cannot call" in text


ASK = {"text": "Checking.", "tool_calls": [{"name": "get_fleet_status", "args": {}}]}
GAVE_UP = {"text": 'The get_fleet_status call failed with "No such tool available".', "tool_calls": []}
DONE = {"text": "All good.", "tool_calls": []}


def cli_result(answer: dict[str, Any] | None, num_turns: int) -> dict[str, Any]:
    """What `claude -p` prints. A clean answer takes 2 turns; each tool the model tried to call itself adds one."""
    out = {"type": "result", "subtype": "success", "is_error": False, "num_turns": num_turns, "stop_reason": "tool_use"}
    out |= {"permission_denials": [], "result": json.dumps(answer), "usage": {"input_tokens": 10, "output_tokens": 3}}
    return out | ({"structured_output": answer} if answer else {})


class ScriptedCli:
    """Answers in place of `claude -p` with `results` in order, each call taking `took_s` on `clock`. A result of
    None hangs until the timeout."""

    def __init__(self, *results: dict[str, Any] | None, took_s: float = 1) -> None:
        self.results, self.took_s, self.now = list(results), took_s, 0.0
        self.prompts: list[str] = []
        self.timeouts: list[float] = []

    def __call__(self, args: list[str], stdin: str, timeout: float) -> str:
        self.prompts.append(stdin)
        self.timeouts.append(timeout)
        self.now += self.took_s
        result = self.results.pop(0)
        if result is None:
            raise subprocess.TimeoutExpired(args, timeout)
        return json.dumps(result)

    def ask(self) -> AIMessage:
        llm = ClaudeCodeProvider(timeout_s=7, run=self, clock=lambda: self.now)
        reply = llm.chat_model().bind_tools([get_fleet_status]).invoke("status?")
        assert isinstance(reply, AIMessage)
        return reply


@pytest.mark.parametrize("lost", [cli_result(GAVE_UP, 3), cli_result(None, 2)], ids=["gave up", "no answer"])
def test_claude_code_asks_again_when_the_model_lost_its_tool_calls(lost: dict[str, Any]) -> None:
    # Regression: the model called GPUOps' tools as the CLI's own, got "No such tool available" and concluded
    # without them.
    cli = ScriptedCli(lost, cli_result(ASK, 2))
    reply = cli.ask()

    assert [c["name"] for c in reply.tool_calls] == ["get_fleet_status"]
    assert cli.prompts[1].startswith(cli.prompts[0])  # the same conversation, then a reminder
    assert "tool_calls" in cli.prompts[1][len(cli.prompts[0]) :]
    assert reply.usage_metadata is not None and reply.usage_metadata["total_tokens"] == 26  # both calls are paid for


@pytest.mark.parametrize("fine", [cli_result(ASK, 6), cli_result(DONE, 2)], ids=["recovered", "done"])
def test_claude_code_asks_once_when_no_tool_call_was_lost(fine: dict[str, Any]) -> None:
    cli = ScriptedCli(fine)
    assert cli.ask().content == fine["structured_output"]["text"]
    assert len(cli.prompts) == 1


def test_claude_code_asks_again_only_once() -> None:
    cli = ScriptedCli(cli_result(GAVE_UP, 3), cli_result(GAVE_UP, 4))
    assert cli.ask().content == GAVE_UP["text"]
    assert len(cli.prompts) == 2


def test_claude_code_asks_again_within_the_time_left() -> None:
    cli = ScriptedCli(cli_result(GAVE_UP, 3), cli_result(ASK, 2), took_s=5)
    cli.ask()
    assert cli.timeouts == [7, 2]

    late = ScriptedCli(cli_result(GAVE_UP, 3), took_s=7)
    assert late.ask().content == GAVE_UP["text"]
    assert len(late.prompts) == 1


def test_claude_code_keeps_the_first_answer_when_asking_again_times_out() -> None:
    cli = ScriptedCli(cli_result(GAVE_UP, 3), None)
    assert cli.ask().content == GAVE_UP["text"]
    assert len(cli.prompts) == 2


def test_claude_code_sees_the_tool_calls_and_results_so_far() -> None:
    cli = FakeCli(answer={"text": "done", "tool_calls": []})
    history = [
        HumanMessage("status?"),
        AIMessage("", tool_calls=[{"name": "get_fleet_status", "args": {"node": "pc"}, "id": "c1"}]),
        ToolMessage("gpu0 at 99 C", tool_call_id="c1"),
    ]
    reply = ClaudeCodeProvider(run=cli).chat_model().bind_tools([get_fleet_status]).invoke(history)

    assert isinstance(reply, AIMessage) and reply.content == "done" and not reply.tool_calls
    assert "gpu0 at 99 C" in cli.calls[-1][1] and '"node": "pc"' in cli.calls[-1][1]


@pytest.mark.parametrize("include_raw", [False, True])
def test_claude_code_gives_structured_output_in_the_requested_shape(include_raw: bool) -> None:
    cli = FakeCli(answer={"healthy": True})
    out: Any = ClaudeCodeProvider(run=cli).chat_model().with_structured_output(Verdict, include_raw=include_raw)

    got = out.invoke("healthy?")
    assert (got["parsed"] if include_raw else got) == Verdict(healthy=True)
    assert cli.schema()["properties"]["healthy"]["type"] == "boolean"  # the CLI is held to the schema


def test_claude_code_reports_a_wrong_shape_as_a_parsing_error_when_raw_is_asked() -> None:
    cli = FakeCli(answer={"healthy": "maybe"})
    out: Any = ClaudeCodeProvider(run=cli).chat_model().with_structured_output(Verdict, include_raw=True)

    got = out.invoke("healthy?")
    assert got["parsed"] is None and got["parsing_error"] is not None


def test_claude_code_runs_headless_on_the_chosen_model_without_its_own_tools() -> None:
    cli = FakeCli(text="ok")
    ClaudeCodeProvider("opus", command="claude.exe", run=cli).chat_model().invoke("hi")

    args = cli.calls[-1][0]
    assert args[0] == "claude.exe" and "-p" in args
    assert args[args.index("--model") + 1] == "opus"
    assert args[args.index("--tools") + 1] == ""  # no Bash, file edits or web from inside GPUOps


def test_claude_code_never_waits_past_its_timeout_but_a_caller_can_ask_for_less() -> None:
    cli = FakeCli(text="ok")
    llm = ClaudeCodeProvider(timeout_s=7, run=cli)
    for timeout_s in (None, 3, 60):
        llm.chat_model(timeout_s).invoke("hi")
    assert [timeout for _, _, timeout in cli.calls] == [7, 3, 7]


def test_claude_code_failures_are_raised_so_the_chain_moves_on() -> None:
    with pytest.raises(RuntimeError, match="not signed in"):
        ClaudeCodeProvider(run=FakeCli(error="not signed in")).chat_model().invoke("hi")


def test_claude_code_turns_a_hung_cli_into_a_timeout() -> None:
    def hangs(args: list[str], stdin: str, timeout: float) -> str:
        raise subprocess.TimeoutExpired(args, timeout)

    with pytest.raises(TimeoutError):
        ClaudeCodeProvider(run=hangs).chat_model().invoke("hi")


CLAUDE = {"ANTHROPIC_API_KEY": "k"}
CLAUDE_CODE = {"CLAUDE_CODE_MODEL": "sonnet"}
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
    [
        (CLAUDE, AnthropicProvider),
        (CLAUDE_CODE, ClaudeCodeProvider),
        (OLLAMA, OllamaProvider),
        (OPENAI, OpenAICompatProvider),
    ],
    ids=["claude", "claude-code", "ollama", "openai-compatible"],
)
def test_one_configured_llm_is_used_on_its_own(env: dict[str, str], kind: type[LlmProvider]) -> None:
    llm = llm_from_env(env)
    assert isinstance(llm, LoggedLlm) and isinstance(llm.provider, kind)


@pytest.mark.parametrize(
    ("env", "cap"), [(CLAUDE, lambda m: m.max_tokens), (OLLAMA, lambda m: m.num_predict)], ids=["claude", "ollama"]
)
def test_configured_llms_get_the_configured_output_cap(env: dict[str, str], cap: Any) -> None:
    assert cap(llm_from_env(env, LlmConfig(max_output_tokens=7)).chat_model()) == 7


def test_configured_llms_coexist_as_one_chain() -> None:
    llm = llm_from_env(CLAUDE | OLLAMA)
    assert isinstance(llm, FallbackLlm)
    assert isinstance(llm.chat_model(), BaseChatModel)


def test_the_subscription_coexists_with_the_api_and_ollama() -> None:
    llm = llm_from_env(CLAUDE_CODE | CLAUDE | OLLAMA)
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


@pytest.mark.parametrize("call", ["plain", "tools", "structured"])
def test_each_call_logs_which_llm_answered_and_how_long_it_took(call: str, caplog: pytest.LogCaptureFixture) -> None:
    model = LoggedLlm("claude-code sonnet", FakeLlm(answers=SAYS, tokens_per_call=10)).chat_model()
    calls: dict[str, Callable[[], object]] = {
        "plain": lambda: model.invoke("status?"),
        "tools": lambda: model.bind_tools([get_fleet_status]).invoke("status?"),
        "structured": lambda: model.with_structured_output(Verdict).invoke("healthy?"),
    }
    with caplog.at_level("INFO", logger="gpuops.llm"):
        calls[call]()
    [line] = [r for r in caplog.records if r.name == "gpuops.llm"]
    assert line.levelname == "INFO" and "claude-code sonnet" in line.message
    assert " s" in line.message and "10 tokens" in line.message


@pytest.mark.parametrize("call", ["plain", "tools", "structured"])
def test_a_fallback_logs_the_failure_then_the_llm_that_answered(call: str, caplog: pytest.LogCaptureFixture) -> None:
    chain = FallbackLlm(
        [LoggedLlm("claude-code sonnet", FakeLlm(down=True)), LoggedLlm("ollama q", FakeLlm(answers=SAYS))]
    )
    model = chain.chat_model()
    calls: dict[str, Callable[[], object]] = {
        "plain": lambda: model.invoke("status?"),
        "tools": lambda: model.bind_tools([get_fleet_status]).invoke("status?"),
        "structured": lambda: model.with_structured_output(Verdict).invoke("healthy?"),
    }
    with caplog.at_level("INFO", logger="gpuops.llm"):
        calls[call]()
    lines = [(r.levelname, r.message) for r in caplog.records if r.name == "gpuops.llm"]
    assert [level for level, _ in lines] == ["WARNING", "INFO"]
    assert "claude-code sonnet" in lines[0][1] and "ollama q" in lines[1][1]


@pytest.mark.integration
def test_the_configured_llm_answers_in_the_requested_shape() -> None:
    try:
        llm = llm_from_env(os.environ)
    except ValueError:
        pytest.skip("no LLM is configured")
    verdict = llm.chat_model().with_structured_output(Verdict).invoke("Is 2 + 2 = 4? healthy=yes")

    assert isinstance(verdict, Verdict)
