"""The bounded tool-calling loop every agent run goes through, and the record of what really happened in it."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from gpuops.agent.prompts import CONCLUDE
from gpuops.domain.agent import Budget
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import TokenLedger

MAX_TOOL_OUTPUT_CHARS = 8_000  # what the model sees of one tool's output; the rest is cut
CONCLUDE_MIN_S = 15.0  # the conclusion gets at least this long, even when the run's time is up


class AgentUnavailable(Exception):
    """The agent can't think right now: the daily token cap is reached, or the LLM provider failed."""


@dataclass
class Trace:
    """What really happened during one run: the ground truth the backend checks the model's claims against."""

    tools_called: set[str] = field(default_factory=set)  # tools that ran without error
    docs_retrieved: set[str] = field(default_factory=set)  # knowledge doc ids the tools returned
    actions_filed: list[str] = field(default_factory=list)  # ActionProposal ids
    exhausted: bool = False  # the run was stopped (budget, stall or daily cap) while the model still wanted tools


class ToolLoop:
    """Runs one bounded tool-calling conversation and its single conclusion. Shared by every agent ability."""

    def __init__(
        self, llm: LlmProvider, ledger: TokenLedger, clock: Callable[[], datetime], stall_after_calls: int
    ) -> None:
        self._llm = llm
        self._ledger = ledger
        self._clock = clock
        self._stall_after_calls = stall_after_calls

    def run[T: BaseModel](
        self, messages: list[BaseMessage], tools: list[BaseTool], budget: Budget, schema: type[T], trace: Trace
    ) -> T | None:
        """Let the model call tools until it stops or a limit is reached (tool calls, seconds, tokens, a stall,
        the daily cap), then ask once for a `schema` conclusion. None if the model can't give a valid one.
        Records every successful tool call in `trace`, and sets trace.exhausted when a limit cut the run short.
        AgentUnavailable if the provider fails. `messages` is left unchanged."""
        messages = list(messages)
        by_name = {t.name: t for t in tools}
        started, calls, tokens, stale = self._clock(), 0, 0, 0
        asked: set[str] = set()  # the tool calls already made, with their arguments
        while True:
            left = budget.timeout_s - (self._clock() - started).total_seconds()
            if (
                calls >= budget.max_tool_calls
                or left <= 0
                or tokens >= budget.max_tokens
                or stale >= self._stall_after_calls
                or self._ledger.exhausted()
            ):
                trace.exhausted = True
                break
            # a call that hangs can't take more than the time left in the run
            model = self._llm.chat_model(timeout_s=left).bind_tools(tools)
            reply = _provider_call(lambda: model.invoke(messages))  # noqa: B023 (called at once)
            # the run's own budget; the daily ledger is charged by the metered provider, for every module's calls
            tokens += _tokens(reply)
            messages.append(reply)
            tool_calls = reply.tool_calls if isinstance(reply, AIMessage) else []
            if not tool_calls:
                break
            for call in tool_calls:
                # every call gets an answer, so the conversation stays valid for the conclusion
                if calls >= budget.max_tool_calls:
                    output = "Not run: the tool budget is spent."
                else:
                    calls += 1
                    output, ok = _run_tool(by_name.get(call["name"]), call["args"])
                    if ok:
                        trace.tools_called.add(call["name"])
                    # a stall is the model asking again what it already asked, or calls that keep failing
                    key = f"{call['name']} {json.dumps(call['args'], sort_keys=True, default=str)}"
                    stale = 0 if ok and key not in asked else stale + 1
                    asked.add(key)
                messages.append(ToolMessage(output, tool_call_id=call["id"]))
        messages.append(HumanMessage(CONCLUDE))
        left = budget.timeout_s - (self._clock() - started).total_seconds()
        return ask_structured(self._llm, schema, messages, max(left, CONCLUDE_MIN_S))


def ask_structured[T: BaseModel](
    llm: LlmProvider, schema: type[T], messages: list[BaseMessage], timeout_s: float
) -> T | None:
    """One structured-output call that waits at most timeout_s. None if the model gave no valid `schema`;
    AgentUnavailable if the provider fails or times out."""
    chat = llm.chat_model(timeout_s=timeout_s).with_structured_output(schema, include_raw=True)
    out = _provider_call(lambda: chat.invoke(messages))  # parsing errors come back in out, they aren't raised
    parsed = out["parsed"] if isinstance(out, dict) else None
    return parsed if isinstance(parsed, schema) else None


def _provider_call[R](call: Callable[[], R]) -> R:
    try:
        return call()
    except Exception as e:  # down, timed out, refused: whatever the provider raises
        raise AgentUnavailable(f"the LLM failed: {e}") from e


def _tokens(reply: Any) -> int:
    return reply.usage_metadata["total_tokens"] if isinstance(reply, AIMessage) and reply.usage_metadata else 0


def _run_tool(tool: BaseTool | None, args: dict[str, Any]) -> tuple[str, bool]:
    """The tool's output, cut to MAX_TOOL_OUTPUT_CHARS, and whether it ran without error. Errors go back to the
    model as text."""
    if tool is None:
        return "Error: no such tool.", False
    try:
        output = str(tool.invoke(args))
    except Exception as e:
        return f"Error: {e}", False
    if len(output) > MAX_TOOL_OUTPUT_CHARS:
        output = f"{output[:MAX_TOOL_OUTPUT_CHARS]}\n[cut: {len(output) - MAX_TOOL_OUTPUT_CHARS} more characters]"
    return output, True
