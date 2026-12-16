"""The bounded tool-calling loop every agent run goes through, and the record of what really happened in it."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from gpuops.agent.prompts import CONCLUDE
from gpuops.domain.agent import Budget
from gpuops.llm.base import LlmProvider


@dataclass
class Trace:
    """What really happened during one run: the ground truth the backend checks the model's claims against."""

    tools_called: set[str] = field(default_factory=set)  # tools that ran without error
    docs_retrieved: set[str] = field(default_factory=set)  # knowledge doc ids the tools returned
    actions_filed: list[str] = field(default_factory=list)  # ActionProposal ids
    exhausted: bool = False  # the run was stopped (budget, stall or daily cap) while the model still wanted tools


class TokenLedger:
    """The daily token cap shared by all runs. It starts again at midnight UTC of the injected clock."""

    def __init__(self, daily_tokens: int, clock: Callable[[], datetime]) -> None:
        self._daily_tokens = daily_tokens
        self._clock = clock
        self._day = clock().date()
        self._spent = 0

    def spend(self, tokens: int) -> None:
        self._roll_over()
        self._spent += tokens

    def exhausted(self) -> bool:
        self._roll_over()
        return self._spent >= self._daily_tokens

    def _roll_over(self) -> None:
        if (today := self._clock().date()) != self._day:
            self._day, self._spent = today, 0


class ToolLoop:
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
        Records every successful tool call in `trace`, and sets trace.exhausted when a limit cut the run short."""
        chat = self._llm.chat_model()
        model = chat.bind_tools(tools)
        by_name = {t.name: t for t in tools}
        started, calls, tokens, stale = self._clock(), 0, 0, 0
        seen: set[tuple[str, str]] = set()  # (tool, output) pairs already returned
        while True:
            elapsed = (self._clock() - started).total_seconds()
            if (
                calls >= budget.max_tool_calls
                or elapsed >= budget.timeout_s
                or tokens >= budget.max_tokens
                or stale >= self._stall_after_calls
                or self._ledger.exhausted()
            ):
                trace.exhausted = True
                break
            reply = model.invoke(messages)
            used = reply.usage_metadata["total_tokens"] if isinstance(reply, AIMessage) and reply.usage_metadata else 0
            tokens += used
            self._ledger.spend(used)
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
                    new = ok and (call["name"], output) not in seen
                    seen.add((call["name"], output))
                    stale = 0 if new else stale + 1
                messages.append(ToolMessage(output, tool_call_id=call["id"]))
        messages.append(HumanMessage(CONCLUDE))
        try:
            return cast(T, chat.with_structured_output(schema).invoke(messages))
        except Exception:  # an invalid or missing answer, whatever the provider raises
            return None


def _run_tool(tool: BaseTool | None, args: dict[str, Any]) -> tuple[str, bool]:
    """The tool's output, and whether it ran without error. Errors go back to the model as text."""
    if tool is None:
        return "Error: no such tool.", False
    try:
        return str(tool.invoke(args)), True
    except Exception as e:
        return f"Error: {e}", False
