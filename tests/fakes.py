"""Fakes for the parts that would otherwise need a network, a model or a GPU."""

import hashlib
import json
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from statistics import mean
from typing import Any, cast
from uuid import uuid4

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ValidationError

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.actions import ActionProposal, ApprovalStatus
from gpuops.domain.decisions import Decision, Question
from gpuops.domain.fleet import CloudOffer, GpuRequirement, Node
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Assignment, Job, JobStatus, JobStatusReport, NodeOrders, RunState
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.notifications import Notification
from gpuops.domain.telemetry import GpuPoint, SystemPoint, TelemetryBatch
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.knowledge.embedder import Embedder
from gpuops.llm.base import LlmProvider
from gpuops.node_agent.control_plane import ControlPlane, ControlPlaneUnavailable, JobNotPlaced
from gpuops.node_agent.executors.base import JobExecutor, JobHandle, JobStartFailed
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.storage.base import ActionStore, IncidentStore, JobStore, MetricsStore, NodeStore, RuleStore
from gpuops.telegram.transport import Button, ChatTransport, Incoming, TransportFailed
from gpuops_job import JobState


class FakeClock:
    def __init__(self, start: datetime = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class RecordingNotifier(Notifier):
    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def notify(self, notification: Notification) -> None:
        self.sent.append(notification)


class FailingNotifier(Notifier):
    """A channel that is down."""

    def notify(self, notification: Notification) -> None:
        raise NotificationFailed("channel down")


class InMemoryRuleStore(RuleStore):
    def __init__(self) -> None:
        self._rules: dict[str, MonitoringRule] = {}

    def save(self, rule: MonitoringRule) -> None:
        self._rules[rule.id] = rule

    def delete(self, rule_id: str) -> None:
        self._rules.pop(rule_id, None)

    def list(self) -> list[MonitoringRule]:
        return list(self._rules.values())


class InMemoryMetricsStore(MetricsStore):
    def __init__(self) -> None:
        self._batches: list[TelemetryBatch] = []

    def insert(self, batch: TelemetryBatch) -> None:
        self._batches.append(batch)
        self._batches.sort(key=lambda b: b.collected_at)

    def latest(self, node_id: str) -> TelemetryBatch | None:
        return next((b for b in reversed(self._batches) if b.node_id == node_id), None)

    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        return [b for b in self._batches if b.node_id == node_id and b.collected_at >= since]

    # Not NotImplementedError: that would pass for a piece still to build, when it's the fake that falls short.
    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        points = []
        for start, batches in self._buckets(node_id, since, until, step_s).items():
            gpus = [g for b in batches for g in b.gpus if g.index == gpu_index]
            if gpus:
                points.append(
                    GpuPoint(
                        ts=start,
                        utilization_pct=mean(g.utilization_pct for g in gpus),
                        memory_used_mb=mean(g.memory_used_mb for g in gpus),
                        memory_used_max_mb=max(g.memory_used_mb for g in gpus),
                        temperature_c=mean(g.temperature_c for g in gpus),
                        temperature_max_c=max(g.temperature_c for g in gpus),
                        power_w=mean(g.power_w for g in gpus),
                        throttled=any(g.throttle_reasons for g in gpus),
                    )
                )
        return points

    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        return [
            SystemPoint(
                ts=start,
                cpu_pct=mean(b.system.cpu_pct for b in batches),
                cpu_max_pct=max(b.system.cpu_pct for b in batches),
                ram_used_mb=mean(b.system.ram_used_mb for b in batches),
            )
            for start, batches in self._buckets(node_id, since, until, step_s).items()
        ]

    def prune(self, before: datetime) -> int:
        kept = [b for b in self._batches if b.collected_at >= before]
        pruned, self._batches = len(self._batches) - len(kept), kept
        return pruned

    def _buckets(
        self, node_id: str, since: datetime, until: datetime, step_s: int
    ) -> dict[datetime, list[TelemetryBatch]]:
        """The node's batches in [since, until] by the start of their step_s bucket (aligned on since), oldest first."""
        buckets: dict[datetime, list[TelemetryBatch]] = {}
        for b in self.recent(node_id, since):
            if b.collected_at <= until:
                start = since + timedelta(seconds=(b.collected_at - since).total_seconds() // step_s * step_s)
                buckets.setdefault(start, []).append(b)
        return buckets


class _Counter:
    def __init__(self) -> None:
        self.value = 0


class _Inbox:
    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []


class _ContractChatModel(BaseChatModel):
    """Knows nothing about prompts, tool names or call order: it only follows the chat model contract.

    - Structured output: answers with the first canned answer that validates against the requested schema
      (keys the schema doesn't have are dropped), or raises like a model that can't produce one.
    - Free text with tools bound: plays its script of tool calls (if any), then either stops, or keeps asking for
      a tool forever.
    - Every reply reports tokens_per_call tokens of usage (structured ones too, when asked with include_raw).
    - down: every call fails like a provider that can't be reached.
    """

    answers: list[dict[str, Any]]
    keeps_calling_tools: bool
    counter: _Counter
    script: list[tuple[str, dict[str, Any]]] = []
    tokens_per_call: int = 0
    played: _Counter  # script steps played, shared with the copies bind_tools makes
    tool_names: list[str] = []
    down: bool = False
    inbox: _Inbox  # the last messages the model was given

    def _usage(self) -> Any:
        n = self.tokens_per_call
        return {"input_tokens": n, "output_tokens": 0, "total_tokens": n}

    def _reach(self, messages: Any) -> None:
        self.counter.value += 1
        if isinstance(messages, list):
            self.inbox.messages = list(messages)
        if self.down:
            raise ConnectionError("the LLM can't be reached")

    @property
    def _llm_type(self) -> str:
        return "contract-fake"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        self._reach(messages)
        step = self.played.value
        self.played.value += 1
        if step < len(self.script):
            name, args = self.script[step]
            message = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{step}"}])
        elif self.keeps_calling_tools and self.tool_names:
            message = AIMessage(content="", tool_calls=[{"name": self.tool_names[0], "args": {}, "id": f"call-{step}"}])
        else:
            message = AIMessage(content="I can't tell.")
        message.usage_metadata = self._usage()
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_ContractChatModel":
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"tool_names": names})

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        def answer(messages: Any) -> Any:
            # a real structured call goes through the chat model, so its callbacks (metering, logs) see it
            handlers, run_id = self.callbacks if isinstance(self.callbacks, list) else [], uuid4()
            for handler in handlers:
                with suppress(NotImplementedError):  # a handler that doesn't watch call starts
                    handler.on_chat_model_start({}, [], run_id=run_id)
            try:
                self._reach(messages)
            except ConnectionError as e:
                for handler in handlers:
                    handler.on_llm_error(e, run_id=run_id)
                raise
            raw = AIMessage(content="{}", usage_metadata=self._usage())
            for handler in handlers:
                handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=raw)]]), run_id=run_id)
            if not kwargs.get("include_raw"):
                return parse()
            try:
                return {"raw": raw, "parsed": parse(), "parsing_error": None}
            except (ValueError, ValidationError) as e:  # like LangChain: a parsing error is returned, not raised
                return {"raw": raw, "parsed": None, "parsing_error": e}

        def parse() -> BaseModel:
            if not self.answers:
                raise ValueError("the model gave no structured answer")
            error: ValidationError | None = None
            for payload in self.answers:
                try:
                    fields = {k: v for k, v in payload.items() if k in schema.model_fields}
                    return cast(BaseModel, schema.model_validate(fields))
                except ValidationError as e:
                    error = e
            raise error  # type: ignore[misc]

        return RunnableLambda(answer)


class FakeLlm(LlmProvider):
    """An LLM for contract tests. `answers` are what it says when asked for structured output.
    With keeps_calling_tools it never concludes, to exercise the agent's budget. `calls` counts every call.
    Module tests may also give a script of (tool name, args) calls it makes first, and the tokens each reply uses.
    With down, every call fails like an unreachable provider. `last_prompt` is what it was last given.
    `timeouts` holds the timeout_s each chat model was asked for, in order."""

    def __init__(
        self,
        answers: list[dict[str, Any]] | None = None,
        keeps_calling_tools: bool = False,
        script: list[tuple[str, dict[str, Any]]] | None = None,
        tokens_per_call: int = 0,
        down: bool = False,
    ) -> None:
        self._counter = _Counter()
        self._inbox = _Inbox()
        self.timeouts: list[float | None] = []
        self._model = _ContractChatModel(
            answers=answers or [],
            keeps_calling_tools=keeps_calling_tools,
            counter=self._counter,
            script=script or [],
            tokens_per_call=tokens_per_call,
            played=_Counter(),
            down=down,
            inbox=self._inbox,
        )

    @property
    def calls(self) -> int:
        return self._counter.value

    @property
    def last_prompt(self) -> list[BaseMessage]:
        return self._inbox.messages

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        self.timeouts.append(timeout_s)
        return self._model


class HashEmbedder(Embedder):
    """Deterministic bag-of-words vectors: texts that share words end up close."""

    dimension = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        if any(not text.strip() for text in texts):
            raise ValueError("cannot embed empty or whitespace-only text")
        vectors = []
        for text in texts:
            v = [0.0] * self.dimension
            for word in text.lower().split():
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
            vectors.append(v)
        return vectors


class UnavailableDecisions(DecisionModel):
    """A decision model that is always down, so every decision takes its safe default (usually: ask the agent).
    System tests use it to stay independent of which decisions are delegated."""

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        raise DecisionUnavailable("no decision model in tests")


class ScriptedDecisions(DecisionModel):
    """A decision model with fixed views, blind to question keys: every yes/no gets `yes_no`, every choice the first
    option whose description contains `choose` (unavailable if none does), every score its top level. `asked`
    records each call's questions; `down` makes it unavailable."""

    def __init__(self, yes_no: bool = True, choose: str = "", confidence: float = 0.9, down: bool = False) -> None:
        self.yes_no, self.choose, self.confidence, self.down = yes_no, choose.lower(), confidence, down
        self.asked: list[dict[str, Question]] = []

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        self.asked.append(questions)
        if self.down:
            raise DecisionUnavailable("scripted to be down")
        return {key: Decision(value=self._value(q), confidence=self.confidence) for key, q in questions.items()}

    def _value(self, question: Question) -> bool | str | float:
        if question.type == "yes_no":
            return self.yes_no
        if question.type == "score":
            return float(len(question.levels) - 1)
        picked = [key for key, meaning in question.options.items() if self.choose and self.choose in meaning.lower()]
        if not picked:
            raise DecisionUnavailable(f"no option mentions {self.choose!r}")
        return picked[0]


class InMemoryJobStore(JobStore):
    def __init__(self, *jobs: Job) -> None:
        self._jobs = {job.id: job for job in jobs}
        self.writes = 0

    def save(self, job: Job) -> None:
        self.writes += 1
        self._jobs[job.id] = job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        return [j for j in self._jobs.values() if statuses is None or j.status in statuses]


class FakeExecutor(JobExecutor):
    """Runs nothing. The test sets what each job's process does with `finish` and `checkpoint`.
    A command whose program is in `missing_programs` can't start."""

    def __init__(self) -> None:
        self.started: list[tuple[str, list[int]]] = []
        self.stop_requests: list[str] = []
        self.killed: list[str] = []
        self.missing_programs: set[str] = set()
        self.states: dict[str, RunState] = {}
        self.job_states: dict[str, JobState] = {}
        self._ending: dict[str, RunState] = {}

    def start(self, assignment: Assignment) -> JobHandle:
        job_id = assignment.job_id
        if assignment.command[0] in self.missing_programs:
            raise JobStartFailed(f"{assignment.command[0]}: not found")
        self.started.append((job_id, assignment.gpu_indices))
        self.states[job_id] = "running"
        self.job_states.pop(job_id, None)
        return JobHandle(job_id=job_id, pid=len(self.started))

    def status(self, handle: JobHandle) -> RunState:
        state = self.states[handle.job_id]
        if handle.job_id in self._ending:  # it ends right after this look
            self.states[handle.job_id] = self._ending.pop(handle.job_id)
        return state

    def progress(self, handle: JobHandle) -> JobState:
        return self.job_states.get(handle.job_id, JobState())

    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        return [f"{handle.job_id} {self.states[handle.job_id]}"][-tail:]

    def request_stop(self, handle: JobHandle) -> None:
        self.stop_requests.append(handle.job_id)

    def kill(self, handle: JobHandle) -> None:
        self.killed.append(handle.job_id)
        self.states[handle.job_id] = "failed"

    def finish(self, job_id: str, state: RunState) -> None:
        self.states[job_id] = state

    def finish_while_looked_at(self, job_id: str, state: RunState) -> None:
        """The process ends just after the agent next checks on it."""
        self._ending[job_id] = state

    def checkpoint(self, job_id: str, progress: float, at: datetime) -> None:
        self.job_states[job_id] = JobState(progress, at)


class FakeControlPlane(ControlPlane):
    """Hands out the orders the test sets, and records everything the node agent sends."""

    def __init__(self) -> None:
        self.next_orders = NodeOrders()
        self.batches: list[TelemetryBatch] = []
        self.reports: list[tuple[str, str, JobStatusReport]] = []
        self.not_placed: set[str] = set()  # job ids whose reports it refuses
        self.telemetry_down = False  # telemetry pushes fail

    def push_telemetry(self, batch: TelemetryBatch) -> None:
        if self.telemetry_down:
            raise ControlPlaneUnavailable("telemetry refused")
        self.batches.append(batch)

    def orders(self, node_id: str) -> NodeOrders:
        return self.next_orders

    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> None:
        if job_id in self.not_placed:
            raise JobNotPlaced(job_id)
        self.reports.append((node_id, job_id, report))


class ListSource(TelemetrySource):
    """Gives its batches in order, then None. An exception in the list is raised in its turn."""

    def __init__(self, batches: Sequence[TelemetryBatch | Exception]) -> None:
        self._batches = list(batches)

    def sample(self) -> TelemetryBatch | None:
        item = self._batches.pop(0) if self._batches else None
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        pass


class InMemoryActionStore(ActionStore):
    def __init__(self) -> None:
        self._items: dict[str, ActionProposal] = {}

    def save(self, proposal: ActionProposal) -> None:
        self._items[proposal.id] = proposal

    def get(self, proposal_id: str) -> ActionProposal | None:
        return self._items.get(proposal_id)

    def find_by_key(self, idempotency_key: str) -> ActionProposal | None:
        return next((p for p in self._items.values() if p.idempotency_key == idempotency_key), None)

    def list(self, statuses: list[ApprovalStatus] | None = None) -> list[ActionProposal]:
        return [p for p in self._items.values() if statuses is None or p.status in statuses]


class InMemoryIncidentStore(IncidentStore):
    def __init__(self) -> None:
        self._items: dict[str, IncidentReport] = {}

    def save(self, report: IncidentReport) -> None:
        self._items[report.incident_id] = report

    def get(self, incident_id: str) -> IncidentReport | None:
        return self._items.get(incident_id)

    def list(self, since: datetime | None = None) -> list[IncidentReport]:
        dated = [(r.created_at, r) for r in self._items.values() if r.created_at]
        newest_first = [r for _, r in sorted(dated, key=lambda d: d[0], reverse=True)]
        if since is not None:
            return [r for r in newest_first if r.created_at and r.created_at >= since]
        return newest_first + [r for r in self._items.values() if r.created_at is None]


class InMemoryNodeStore(NodeStore):
    def __init__(self, *nodes: Node) -> None:
        self._items = {node.id: node for node in nodes}

    def upsert(self, node: Node) -> None:
        self._items[node.id] = node

    def get(self, node_id: str) -> Node | None:
        return self._items.get(node_id)

    def list(self) -> list[Node]:
        return list(self._items.values())


class ChatUser(ChatTransport):
    """A chat transport played by the test: it records what the bot sends, and delivers what the user types
    or presses on the next receive. While `down`, sending fails."""

    def __init__(self) -> None:
        self.sent: list[tuple[int, str, list[list[Button]]]] = []
        self.down = False
        self._inbox: list[Incoming] = []

    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        if self.down:
            raise TransportFailed("chat is down")
        self.sent.append((chat_id, text, buttons or []))

    def receive(self) -> list[Incoming]:
        arrived, self._inbox = self._inbox, []
        return arrived

    def says(self, chat_id: int, text: str) -> None:
        self._inbox.append(Incoming(chat_id=chat_id, text=text))

    def presses(self, chat_id: int, button: Button) -> None:
        self._inbox.append(Incoming(chat_id=chat_id, data=button.data))


class FakeControlPlaneApi:
    """The control plane's HTTP API for its clients: actions to approve or reject, questions, and rules from text.
    `client` is what a client is given; `calls` lists every request as "METHOD /path"."""

    def __init__(self, pending: Sequence[str] = (), answer: str = "All good.", failing: bool = False) -> None:
        self.status = {action_id: "pending" for action_id in pending}
        self.answer = answer
        self.failing = failing  # every request answers 500
        self.calls: list[str] = []
        self.questions: list[str] = []
        self.rule_requests: list[str] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle), base_url="http://control-plane")

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(f"{request.method} {request.url.path}")
        parts = request.url.path.strip("/").split("/")
        if self.failing:
            return httpx.Response(500)
        if parts == ["api", "questions"]:
            self.questions.append(json.loads(request.content)["question"])
            grounded = {"evidence": [], "knowledge_sources": [], "confidence": "high", "insufficient_evidence": False}
            return httpx.Response(200, json={"answer": self.answer, **grounded})
        if parts == ["api", "rules", "from-text"]:
            self.rule_requests.append(json.loads(request.content)["text"])
            condition = {"metric": "gpu_temperature_c", "op": ">", "threshold": 85}
            rule = {"id": "rule-1", "created_by": "user", "name": "GPU over 85 C", "conditions": [condition]}
            return httpx.Response(201, json=rule | {"severity": "warning", "action": "notify"})
        if parts[:2] == ["api", "actions"] and len(parts) == 4:
            action_id, verb = parts[2], parts[3]
            if action_id not in self.status:
                return httpx.Response(404)
            if self.status[action_id] != "pending":
                return httpx.Response(409)
            self.status[action_id] = {"approve": "approved", "reject": "rejected"}[verb]
            return httpx.Response(200, json=self._proposal(action_id))
        return httpx.Response(404)

    def _proposal(self, action_id: str) -> dict[str, Any]:
        return {
            "id": action_id,
            "kind": "provision_node",
            "params": {},
            "reason": "a job needs more VRAM than local GPUs have",
            "permission": "approval",
            "status": self.status[action_id],
            "idempotency_key": action_id,
            "created_at": "2026-12-14T09:00:00+00:00",
        }


class CannedMetrics(MetricsStore):
    """Answers every read with the same canned data, whatever the time range."""

    def __init__(
        self,
        latest: TelemetryBatch | None = None,
        gpu: list[GpuPoint] | None = None,
        system: list[SystemPoint] | None = None,
    ) -> None:
        self._latest, self._gpu, self._system = latest, gpu or [], system or []

    def insert(self, batch: TelemetryBatch) -> None:
        self._latest = batch

    def latest(self, node_id: str) -> TelemetryBatch | None:
        return self._latest if self._latest and self._latest.node_id == node_id else None

    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        latest = self.latest(node_id)
        return [latest] if latest else []

    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        return self._gpu

    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        return self._system

    def prune(self, before: datetime) -> int:
        return 0


class CannedCloud(CloudProvider):
    """Lists the same offers for any requirement; renting is not needed by the tests that use it."""

    def __init__(self, name: str, offers: list[CloudOffer]) -> None:
        self.name, self._offers = name, offers

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        return [o for o in self._offers if o.gpus >= requirement.gpus]

    def offer(self, offer_id: str) -> CloudOffer | None:
        return next((o for o in self._offers if o.offer_id == offer_id), None)

    def provision(self, offer: CloudOffer) -> Node:
        raise AssertionError("CannedCloud rents nothing: use SimulatedProvider")

    def nodes(self) -> list[Node]:
        return []

    def stop(self, node_id: str) -> None:
        raise KeyError(node_id)

    def terminate(self, node_id: str) -> None:
        raise KeyError(node_id)


class FakeNvmlError(Exception):
    pass


class FakeNvmlGpu(BaseModel):
    """One GPU as NVML reports it: bytes, milliwatts, and None for a sensor the card lacks (NVMLError)."""

    uuid: str
    util: int = 50
    mem_util: int = 40
    used_bytes: int = 8 * 1024**3
    total_bytes: int = 32 * 1024**3
    temp: int = 60
    power_mw: int = 300_000
    sm_clock: int = 2500
    mem_clock: int = 14000
    fan: int | None = 40
    throttle: int = 0  # bitmask of the nvmlClocksEventReason* flags
    processes: list[tuple[int, str, int | None]] = []  # (pid, name, used bytes or None under WDDM)


class FakeNvml:
    """The parts of the pynvml module that NvmlSource calls, over a list of fake GPUs."""

    NVMLError = FakeNvmlError
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    nvmlClocksEventReasonHwSlowdown = 0x8
    nvmlClocksEventReasonSwThermalSlowdown = 0x20
    nvmlClocksEventReasonSwPowerCap = 0x4

    def __init__(self, gpus: list[FakeNvmlGpu], cuda: int = 12080, fail_on_handles: bool = False) -> None:
        self.gpus = gpus
        self.cuda = cuda
        self.fail_on_handles = fail_on_handles
        self.initialised = False

    def nvmlInit(self) -> None:
        self.initialised = True

    def nvmlShutdown(self) -> None:
        self.initialised = False

    def nvmlDeviceGetCount(self) -> int:
        return len(self.gpus)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> FakeNvmlGpu:
        if self.fail_on_handles:
            raise FakeNvmlError("GPU is lost")
        return self.gpus[index]

    def nvmlDeviceGetUUID(self, gpu: FakeNvmlGpu) -> str:
        return gpu.uuid

    def nvmlDeviceGetUtilizationRates(self, gpu: FakeNvmlGpu) -> Any:
        return _Obj(gpu=gpu.util, memory=gpu.mem_util)

    def nvmlDeviceGetMemoryInfo(self, gpu: FakeNvmlGpu) -> Any:
        return _Obj(used=gpu.used_bytes, total=gpu.total_bytes)

    def nvmlDeviceGetTemperature(self, gpu: FakeNvmlGpu, sensor: int) -> int:
        return gpu.temp

    def nvmlDeviceGetPowerUsage(self, gpu: FakeNvmlGpu) -> int:
        return gpu.power_mw

    def nvmlDeviceGetClockInfo(self, gpu: FakeNvmlGpu, clock: int) -> int:
        return gpu.sm_clock if clock == self.NVML_CLOCK_SM else gpu.mem_clock

    def nvmlDeviceGetFanSpeed(self, gpu: FakeNvmlGpu) -> int:
        if gpu.fan is None:
            raise FakeNvmlError("Not Supported")
        return gpu.fan

    def nvmlDeviceGetCurrentClocksEventReasons(self, gpu: FakeNvmlGpu) -> int:
        return gpu.throttle

    def nvmlDeviceGetComputeRunningProcesses(self, gpu: FakeNvmlGpu) -> list[Any]:
        return [_Obj(pid=pid, usedGpuMemory=used) for pid, _, used in gpu.processes]

    def nvmlSystemGetProcessName(self, pid: int) -> str:
        names = {p: name for gpu in self.gpus for p, name, _ in gpu.processes}
        if pid not in names:
            raise FakeNvmlError("Not Found")
        return names[pid]

    def nvmlSystemGetDriverVersion(self) -> str:
        return "580.97"

    def nvmlSystemGetCudaDriverVersion(self) -> int:
        return self.cuda


class FakePsutil:
    """psutil's cpu_percent and virtual_memory, with fixed readings."""

    def __init__(self, cpu: float = 12.5, used_bytes: int = 16 * 1024**3, total_bytes: int = 64 * 1024**3) -> None:
        self.cpu = cpu
        self.used_bytes = used_bytes
        self.total_bytes = total_bytes

    def cpu_percent(self) -> float:
        return self.cpu

    def virtual_memory(self) -> Any:
        return _Obj(used=self.used_bytes, total=self.total_bytes)


class _Obj:
    """A bag of attributes, like the structs NVML and psutil return."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)
