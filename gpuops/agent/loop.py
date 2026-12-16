"""The bounded tool-calling loop every agent run goes through, and the record of what really happened in it."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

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

    def spend(self, tokens: int) -> None:
        raise NotImplementedError

    def exhausted(self) -> bool:
        raise NotImplementedError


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
        raise NotImplementedError
