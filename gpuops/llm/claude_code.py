"""Claude through the locally signed-in Claude Code CLI (`claude -p`), so calls run on the Claude subscription
instead of an API key. Needs `claude` installed and logged in (`claude /login`) on the machine running GPUOps."""

import json
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.ai import add_usage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_json_schema, convert_to_openai_tool
from pydantic import BaseModel, ConfigDict

from gpuops.llm.base import LlmProvider

DEFAULT_MODEL = "sonnet"

# (CLI arguments, text sent on stdin, timeout in seconds) -> what the CLI printed on stdout
Runner = Callable[[list[str], str, float], str]

# the CLI's own system prompt is replaced: the conversation, GPUOps' system prompt included, comes on stdin
SYSTEM = (
    "You are the language model behind GPUOps. The conversation so far is given as a transcript. "
    "Reply to its last message as the assistant. You have no tools of your own and cannot call any tool directly. "
    "When GPUOps tools are listed, request them by listing them in the tool_calls field of your JSON answer: "
    "GPUOps runs them and sends you their results in the next turn."
)
# after the tool list: told only "tools you may call", the model called them as its own and got "No such tool"
TOOLS_INTRO = (
    "GPUOps tools. You cannot call these yourself: calling one directly fails. To use them, answer with their "
    "names and args in tool_calls (several at once if useful); GPUOps runs them and replies with the results. "
    "Leave tool_calls empty only when you are done and give your answer in text."
)
ASK_AGAIN = (
    "Reminder: your previous attempt at this reply tried to call a tool directly. That failed and nothing ran, but "
    "the GPUOps tools do work. Don't call any tool yourself: put every call you want in the tool_calls field of your "
    "answer. If you need no more tools, leave tool_calls empty and answer in text."
)
CLEAN_TURNS = 2  # the turns the CLI counts for a schema answer; each tool the model tried to call itself adds one


class ClaudeCodeProvider(LlmProvider):
    """Chat models backed by one headless `claude -p` call per request, with Claude Code's own tools, settings
    and MCP servers turned off. Tool calls and structured output go through the CLI's --json-schema."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 180,
        max_output_tokens: int = 4096,
        command: str = "claude",
        run: Runner | None = None,  # tests answer in place of the CLI
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._timeout_s = timeout_s
        self._settings: dict[str, Any] = {
            "model": model,
            "command": command,
            "run": run or _cli(max_output_tokens),
            "clock": clock,
        }
        self._model = _ClaudeCode(**self._settings, timeout_s=timeout_s)

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None or timeout_s >= self._timeout_s:
            return self._model
        return _ClaudeCode(**self._settings, timeout_s=timeout_s)


def _cli(max_output_tokens: int) -> Runner:
    env = os.environ | {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output_tokens)}

    def run(args: list[str], stdin: str, timeout: float) -> str:
        # which() finds claude.cmd / claude.exe on Windows; the prompt goes on stdin to stay clear of argv limits
        command = [shutil.which(args[0]) or args[0], *args[1:]]
        done = subprocess.run(
            command, input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env
        )
        return done.stdout or done.stderr

    return run


class _ClaudeCode(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    command: str
    run: Runner
    clock: Callable[[], float]
    timeout_s: float

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        return self.bind(tools=[convert_to_openai_tool(t)["function"] for t in tools], **kwargs)

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, Any]:
        model = self.bind(json_schema=convert_to_json_schema(schema))

        def parse(reply: AIMessage) -> Any:
            data = json.loads(str(reply.content))
            return schema.model_validate(data) if isinstance(schema, type) and issubclass(schema, BaseModel) else data

        if not include_raw:
            return model | RunnableLambda(parse)

        def parse_raw(raw: AIMessage) -> dict[str, Any]:
            try:
                return {"raw": raw, "parsed": parse(raw), "parsing_error": None}
            except Exception as e:  # a wrong shape is reported, like the other providers do
                return {"raw": raw, "parsed": None, "parsing_error": e}

        return model | RunnableLambda(parse_raw)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = _transcript(messages)
        if tools:
            json_schema = _tool_answer(tools)
            prompt += f"\n\n{TOOLS_INTRO}\n" + json.dumps(tools, indent=1)
        args = [self.command, "-p", "--output-format", "json", "--model", self.model, "--tools", ""]
        args += ["--no-session-persistence", "--setting-sources", "", "--strict-mcp-config", "--system-prompt", SYSTEM]
        if json_schema:
            args += ["--json-schema", json.dumps(json_schema)]
        started = self.clock()
        out = self._ask(args, prompt, self.timeout_s)
        reply = _reply(out, json_schema, bool(tools))
        left = self.timeout_s - (self.clock() - started)
        if tools and left > 0 and _lost_tool_calls(out):
            try:
                again = _reply(self._ask(args, f"{prompt}\n\n{ASK_AGAIN}", left), json_schema, True)
            except TimeoutError:
                pass  # the first answer is still better than none
            else:
                again.usage_metadata = add_usage(reply.usage_metadata, again.usage_metadata)
                reply = again
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _ask(self, args: list[str], prompt: str, timeout_s: float) -> dict[str, Any]:
        """One CLI call's result. TimeoutError when it hangs, RuntimeError when the CLI reports a failure."""
        try:
            out: dict[str, Any] = json.loads(self.run(args, prompt, timeout_s))
        except subprocess.TimeoutExpired as e:
            raise TimeoutError(f"claude -p gave no answer within {timeout_s} s") from e
        if out.get("is_error"):
            raise RuntimeError(f"claude -p failed: {out.get('result')}")
        return out


def _lost_tool_calls(out: dict[str, Any]) -> bool:
    """Whether the model seems to have called GPUOps' tools as the CLI's own ("No such tool available") and then
    answered without requesting any. It can also be a clean answer that took an extra turn: that costs one call."""
    answer = out.get("structured_output")
    if not isinstance(answer, dict):
        return True
    return not answer.get("tool_calls") and out.get("num_turns", CLEAN_TURNS) > CLEAN_TURNS


def _transcript(messages: list[BaseMessage]) -> str:
    """The conversation as text, one block per message, tool calls and their results included."""
    blocks = []
    for m in messages:
        text = m.content if isinstance(m.content, str) else json.dumps(m.content)
        if isinstance(m, AIMessage) and m.tool_calls:
            text += "\n[tool calls] " + json.dumps([{"name": c["name"], "args": c["args"]} for c in m.tool_calls])
        role = f"tool result ({m.tool_call_id})" if isinstance(m, ToolMessage) else m.type
        blocks.append(f"[{role}]\n{text}")
    return "\n\n".join(blocks)


def _tool_answer(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """The shape of a reply that may call tools: some text, and the calls to make (none to stop)."""
    call = {
        "type": "object",
        "properties": {"name": {"enum": [t["name"] for t in tools]}, "args": {"type": "object"}},
        "required": ["name", "args"],
    }
    return {
        "type": "object",
        "properties": {"text": {"type": "string"}, "tool_calls": {"type": "array", "items": call}},
        "required": ["text", "tool_calls"],
    }


def _reply(out: dict[str, Any], json_schema: dict[str, Any] | None, with_tools: bool) -> AIMessage:
    usage = out.get("usage") or {}
    read = usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
    read += usage.get("cache_creation_input_tokens", 0)
    tokens = {"input_tokens": read, "output_tokens": usage.get("output_tokens", 0)}
    tokens["total_tokens"] = tokens["input_tokens"] + tokens["output_tokens"]
    answer = out.get("structured_output")
    if with_tools and isinstance(answer, dict):
        calls = [
            {"name": c["name"], "args": c.get("args") or {}, "id": f"call_{uuid.uuid4().hex[:12]}"}
            for c in answer.get("tool_calls") or []
        ]
        return AIMessage(answer.get("text", ""), tool_calls=calls, usage_metadata=tokens)
    content = json.dumps(answer) if json_schema else str(out.get("result", ""))
    return AIMessage(content, usage_metadata=tokens)
