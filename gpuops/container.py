"""Composition root: the only module that picks implementations and wires them together.

Production uses build_system with real implementations chosen from config; tests pass fakes.
Background loops call System.tick on a timer; tests call it directly so every run is deterministic.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from itertools import count
from pathlib import Path
from typing import get_args

from fastapi import FastAPI

from gpuops.actions.service import ActionHandler, ActionService
from gpuops.agent.agent import Agent
from gpuops.agent.desk import IncidentDesk
from gpuops.agent.tools import Backend
from gpuops.api.app import create_app
from gpuops.api.services import Services
from gpuops.decisions.base import DecisionModel
from gpuops.domain.actions import (
    ActionKind,
    ActionProposal,
    CancelJob,
    ChangeJobImportance,
    CreateMonitoringRule,
    MoveJob,
    ProvisionNode,
    ScheduleJob,
    SendNotification,
    StopNode,
)
from gpuops.domain.agent import AgentLimits
from gpuops.domain.decisions import Answerer, DecisionRoutes
from gpuops.domain.fleet import FleetConfig, NodeConfig
from gpuops.domain.jobs import SchedulingConfig
from gpuops.domain.monitoring import Anomaly
from gpuops.domain.notifications import Notification
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.fleet.cloud.burst import CloudBurst
from gpuops.fleet.cloud.planner import BurstPlanner
from gpuops.fleet.state import FleetState
from gpuops.guard import attempt
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import VectorStore
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import MeteredLlm, TokenLedger
from gpuops.llm.ollama import OllamaProvider
from gpuops.llm.openai_compat import OpenAICompatProvider
from gpuops.monitoring.monitor import Monitor
from gpuops.monitoring.rule_book import RuleBook, builtin_rules
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops.node_agent.sources.nvml import NvmlSource
from gpuops.node_agent.sources.replay import ReplaySource
from gpuops.node_agent.sources.ssh import SshSource, ssh_runner
from gpuops.notify.base import Notifier
from gpuops.scheduler.placement import BestFitPlacement
from gpuops.scheduler.scheduler import Scheduler
from gpuops.storage.sqlite import (
    SqliteActionStore,
    SqliteIncidentStore,
    SqliteJobStore,
    SqliteMetricsStore,
    SqliteNodeStore,
    SqliteRuleStore,
)
from gpuops.telegram.bot import Api, TelegramBot
from gpuops.telegram.transport import ChatTransport

TELEMETRY_RETENTION = timedelta(days=7)  # raw samples older than this are deleted
CHUNK_CHARS = 1500  # knowledge base chunks
TOP_K = 5  # search hits when the agent gives no k


@dataclass
class Dependencies:
    """The swappable parts build_system can't pick from config alone."""

    llm: LlmProvider
    notifier: Notifier
    embedder: Embedder
    vector_store: VectorStore
    clock: Callable[[], datetime]
    answerers: dict[Answerer, DecisionModel]  # jev, llm, ollama; chained per need by DecisionRoutes
    cloud_providers: dict[str, CloudProvider] = field(default_factory=dict)


@dataclass
class System:
    api: FastAPI
    tick: Callable[[], None]  # one cycle: rules, investigations, placement, approved actions


def build_system(
    fleet: FleetConfig,
    db_path: Path,
    collector_token: str,
    deps: Dependencies,
    limits: AgentLimits,
    scheduling: SchedulingConfig | None = None,
    decision_routes: DecisionRoutes | None = None,  # None: the defaults in DecisionRoutes
) -> System:
    """The control plane on one SQLite file: its API, and the tick a background loop calls every few seconds."""
    clock = deps.clock
    metrics, nodes, jobs = SqliteMetricsStore(db_path), SqliteNodeStore(db_path), SqliteJobStore(db_path)
    incidents = SqliteIncidentStore(db_path)

    state = FleetState(fleet, nodes, metrics, clock)
    burst = CloudBurst(deps.cloud_providers, fleet.cloud, nodes)
    placement = BestFitPlacement(scheduling or SchedulingConfig())
    scheduler = Scheduler(jobs, placement, clock, _ids_in_creation_order(), could_rent=burst.could_hold)
    rules = RuleBook(SqliteRuleStore(db_path), builtin_rules(fleet.defaults), nodes)
    run = _action_runner(scheduler, burst, rules, deps.notifier)
    handlers: dict[ActionKind, ActionHandler] = dict.fromkeys(get_args(ActionKind), run)
    actions = ActionService(SqliteActionStore(db_path), deps.notifier, handlers, clock)

    reserve = fleet.defaults.vram_reserve_gb
    knowledge = KnowledgeBase(TextConverter(), Chunker(CHUNK_CHARS), deps.embedder, deps.vector_store, TOP_K)
    ledger = TokenLedger(limits.daily_tokens, clock)  # one daily cap for every LLM call
    backend = Backend(
        metrics=metrics,
        nodes=nodes,
        jobs=jobs,
        knowledge=knowledge,
        cloud_offers=burst.offers,
        estimate=lambda spec: scheduler.estimate(spec, state.gpu_states(), reserve),
        propose=actions.propose,
        clock=clock,
    )
    agent = Agent(MeteredLlm(deps.llm, ledger), backend, limits, ledger)
    desk = IncidentDesk(agent.investigate, incidents, deps.notifier, knowledge)
    monitor = Monitor(rules, metrics, nodes, deps.notifier, clock, fleet.defaults.heartbeat_timeout_s)
    planner = BurstPlanner(scheduler, burst, actions)
    investigated = {j.id for j in scheduler.jobs("failed")}  # failures from before this start are not redone

    def check() -> list[Anomaly]:
        placements = [j.placement for j in scheduler.jobs("running") if j.placement]
        busy = {(p.node_id, i) for p in placements if p.node_id for i in p.gpu_indices}  # rules "while a job runs"
        return monitor.check(busy)

    def tick() -> None:
        # Each step is attempted on its own, so one that fails (a store, a provider, a bug) never stops the others.
        attempt("refreshing node status", state.refresh)  # first: monitoring and placement read it
        to_investigate = {r.id for r in attempt("reading rules", rules.list) or [] if r.action == "investigate"}
        for anomaly in attempt("checking rules", check) or []:
            if anomaly.rule_id in to_investigate:
                attempt(f"investigating {anomaly.rule_id} on {anomaly.node_id}", partial(desk.investigate, anomaly))
        for job in attempt("reading failed jobs", lambda: scheduler.jobs("failed")) or []:
            if job.id not in investigated:
                investigated.add(job.id)
                attempt(f"investigating failed job {job.id}", partial(desk.investigate, job))
        attempt("running approved actions", actions.run_approved)
        attempt("placing jobs", lambda: scheduler.cycle(state.gpu_states(), reserve))
        attempt("planning cloud nodes", planner.plan)
        attempt("pruning telemetry", lambda: metrics.prune(clock() - TELEMETRY_RETENTION))

    services = Services(state, scheduler, rules, actions, incidents, desk, agent, collector_token, clock)
    return System(create_app(services), tick)


def _ids_in_creation_order() -> Callable[[], str]:
    """Ids that sort in the order they're made, across restarts too: this start's time, then a counter."""
    started, made = time.time_ns(), count()
    return lambda: f"{started:x}{next(made):06x}"


def _action_runner(scheduler: Scheduler, burst: CloudBurst, rules: RuleBook, notifier: Notifier) -> ActionHandler:
    """What each kind of action does once it may run."""

    def run(proposal: ActionProposal) -> None:
        match proposal.action:
            case ScheduleJob(spec=spec):
                scheduler.submit(spec)
            case CancelJob(job_id=job_id):
                scheduler.cancel(job_id)
            case MoveJob(job_id=job_id):
                scheduler.move(job_id)
            case ChangeJobImportance(job_id=job_id, importance=importance):
                scheduler.set_importance(job_id, importance)
            case ProvisionNode(provider=provider, offer_id=offer_id):
                burst.provision(provider, offer_id)
            case StopNode(node_id=node_id):
                burst.stop(node_id)
            case CreateMonitoringRule(rule=draft):
                rules.add(draft)
            case SendNotification(severity=severity, title=title, text=text):
                notifier.notify(
                    Notification(severity=severity, title=title, text=text, incident_id=proposal.incident_id)
                )

    return run


@dataclass
class ChatBot:
    notify: Callable[[Notification], None]  # show a notification in the administrator's chat
    poll: Callable[[], None]  # handle what the administrator typed or pressed since the last poll


def build_bot(chat: ChatTransport, api: Api, admin_chat_id: int) -> ChatBot:
    """The chat bot: a client of the control plane's API that also receives its notifications."""
    bot = TelegramBot(chat, api, admin_chat_id)
    return ChatBot(bot.notify, bot.poll)


def telemetry_source(node: NodeConfig, clock: Callable[[], datetime]) -> TelemetrySource:
    """The source a node agent samples, picked by the node's `source` in fleet.yaml."""
    match node.source:
        case "nvml":
            return NvmlSource(node.id, clock)
        case "ssh":
            assert node.ssh is not None  # FleetConfig refuses ssh nodes without settings
            return SshSource(node.id, clock, ssh_runner(node.ssh))
        case "replay":
            assert node.replay_file is not None
            return ReplaySource(Path(node.replay_file), node.id)


def llm_from_env(env: Mapping[str, str]) -> LlmProvider:
    """LLM_PROVIDER picks the chat model: "ollama" (OLLAMA_URL, OLLAMA_MODEL) or "hosted" (LLM_MODEL, LLM_API_KEY,
    optional LLM_BASE_URL for any OpenAI-compatible API). Hosted is the default. ValueError for anything else."""
    provider = env.get("LLM_PROVIDER", "hosted")
    if provider == "ollama":
        return OllamaProvider(env["OLLAMA_URL"], env["OLLAMA_MODEL"])
    if provider == "hosted":
        return OpenAICompatProvider(env["LLM_MODEL"], env["LLM_API_KEY"], env.get("LLM_BASE_URL"))
    raise ValueError(f"LLM_PROVIDER must be 'ollama' or 'hosted', not {provider!r}")
