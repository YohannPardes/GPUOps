"""Composition root: the only module that picks implementations and wires them together.

Production uses build_system with real implementations chosen from config; tests pass fakes.
Background loops call System.tick on a timer; tests call it directly so every run is deterministic.
"""

import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import count
from pathlib import Path
from threading import Event
from typing import get_args

import httpx
from fastapi import FastAPI
from qdrant_client import QdrantClient

from gpuops.actions.service import ActionHandler, ActionService
from gpuops.agent.agent import Agent
from gpuops.agent.desk import IncidentDesk
from gpuops.agent.tools import Backend
from gpuops.agent.triage import Triage
from gpuops.api.app import create_app
from gpuops.api.services import Services
from gpuops.config import AppConfig, KnowledgeConfig, LlmConfig
from gpuops.decisions.base import DecisionModel
from gpuops.decisions.fallback import FallbackDecisions
from gpuops.decisions.jev import JevDecisionModel
from gpuops.decisions.llm import LlmDecisionModel
from gpuops.decisions.rules import RuleDecisions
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
from gpuops.domain.decisions import Answerer, DecisionRoutes, TriageConfig
from gpuops.domain.fleet import FleetConfig, NodeConfig
from gpuops.domain.jobs import SchedulingConfig
from gpuops.domain.monitoring import Anomaly, Severity
from gpuops.domain.notifications import Notification
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.fleet.cloud.burst import CloudBurst
from gpuops.fleet.cloud.planner import BurstPlanner
from gpuops.fleet.cloud.simulated import SimulatedProvider
from gpuops.fleet.state import FleetState
from gpuops.guard import attempt
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.converters.process import ProcessConverter
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.openai_embedder import OpenAICompatEmbedder
from gpuops.knowledge.qdrant_store import QdrantVectorStore
from gpuops.knowledge.vector_store import VectorStore
from gpuops.llm.anthropic import DEFAULT_MODEL as ANTHROPIC_MODEL
from gpuops.llm.anthropic import AnthropicProvider
from gpuops.llm.base import LlmProvider
from gpuops.llm.claude_code import ClaudeCodeProvider
from gpuops.llm.fallback import FallbackLlm
from gpuops.llm.logged import LoggedLlm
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
from gpuops.notify.ntfy import NtfyNotifier
from gpuops.notify.router import NotificationRouter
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
from gpuops.telegram.bot_api import TelegramBotApi
from gpuops.telegram.transport import ChatTransport

TELEMETRY_RETENTION = timedelta(days=7)  # raw samples older than this are deleted
CHUNK_CHARS = 1500  # knowledge base chunks
TOP_K = 5  # search hits when the agent gives no k
# How long past its question budget an answer may still come: the budget is checked between steps, so one LLM
# call may be in flight when it runs out, and the concluding call follows. Each takes up to Ollama's 120 s timeout.
ANSWER_OVERRUN_S = 240
BOT_QUESTION_WORKERS = 4  # questions the chat bot has the agent answer at once
DEFAULT_LLM = LlmConfig()  # what every LLM call may produce, when config.yaml is not read (e.g. the evaluation)


@dataclass
class Dependencies:
    """The swappable parts build_system can't pick from config alone."""

    llm: LlmProvider
    notifier: Notifier
    embedder: Embedder
    vector_store: VectorStore
    clock: Callable[[], datetime]
    # jev and ollama, when configured (see answerers_from_env). build_system adds "llm", on the metered chat model,
    # and "rules"; an answerer given here replaces the one it would add. DecisionRoutes chains them per need.
    answerers: dict[Answerer, DecisionModel]
    cloud_providers: dict[str, CloudProvider] = field(default_factory=dict)
    converter: DocumentConverter = field(default_factory=TextConverter)  # how the knowledge base reads documents
    chat_bot: "ChatBot | None" = None  # also a channel of notifier; the entry point runs its loop


@dataclass
class System:
    api: FastAPI
    tick: Callable[[], None]  # one cycle: rules, investigations, placement, approved actions
    decisions: dict[str, DecisionModel]  # one chain per need of DecisionRoutes: "fast", "cheap", "quality", ...


def build_dependencies(config: AppConfig, fleet: FleetConfig, env: Mapping[str, str]) -> Dependencies:
    """The real implementations: the LLM from the environment (llm_from_env), ntfy when NTFY_TOPIC_URL is set,
    embeddings and Qdrant from config.knowledge (EMBEDDINGS_API_KEY if the API needs one), Docling in a worker
    process when config.knowledge.docling, the simulated cloud provider when fleet.yaml enables it, the answerers
    that need settings (answerers_from_env), and the Telegram chat bot when TELEGRAM_BOT_TOKEN and
    TELEGRAM_ADMIN_CHAT_ID are set: it talks to this control plane's own API and gets every notification."""
    channels: list[tuple[Notifier, Severity]] = []
    if topic := env.get("NTFY_TOPIC_URL"):
        channels.append((NtfyNotifier(topic, env.get("NTFY_TOKEN")), "critical"))
    bot = None
    if (token := env.get("TELEGRAM_BOT_TOKEN")) and (admin := env.get("TELEGRAM_ADMIN_CHAT_ID")):
        api = control_plane_client(f"http://127.0.0.1:{config.server.port}", config.agent)
        bot = build_bot(TelegramBotApi(token), api, int(admin), question_workers=BOT_QUESTION_WORKERS)
        channels.append((bot, "info"))
    simulated = fleet.cloud.providers.get("simulated")
    return Dependencies(
        llm=llm_from_env(env, config.llm),
        notifier=NotificationRouter(channels),
        embedder=_embedder(config.knowledge, env),
        vector_store=_vector_store(config.knowledge),
        clock=lambda: datetime.now(UTC),
        answerers=answerers_from_env(env, config.llm),
        cloud_providers=(
            {"simulated": SimulatedProvider(simulated.offers, fleet.gpu_models)}
            if simulated and simulated.enabled
            else {}
        ),
        converter=_converter(config.knowledge),
        chat_bot=bot,
    )


def build_knowledge(config: KnowledgeConfig, env: Mapping[str, str]) -> KnowledgeBase:
    """The knowledge base the control plane searches, as config.knowledge sets it up, for tools that only ingest."""
    return _knowledge_base(_converter(config), _embedder(config, env), _vector_store(config))


def _knowledge_base(converter: DocumentConverter, embedder: Embedder, store: VectorStore) -> KnowledgeBase:
    # one place for the chunking settings, so ingested documents are cut the way build_system expects
    return KnowledgeBase(converter, Chunker(CHUNK_CHARS), embedder, store, TOP_K)


def _embedder(config: KnowledgeConfig, env: Mapping[str, str]) -> Embedder:
    return OpenAICompatEmbedder(
        config.embeddings_url,
        config.embeddings_model,
        config.dimension,
        timeout=config.embeddings_timeout_s,
        api_key=env.get("EMBEDDINGS_API_KEY"),  # left empty in .env: no key
    )


def _vector_store(config: KnowledgeConfig) -> VectorStore:
    url = config.qdrant_url
    client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url)
    return QdrantVectorStore(client, config.collection, config.dimension)


def _converter(config: KnowledgeConfig) -> DocumentConverter:
    return _docling() if config.docling else TextConverter()


def _docling() -> DocumentConverter:
    """Docling in its worker process. Imported here: it is an optional group, and slow to import."""
    from gpuops.knowledge.converters.docling import DoclingConverter

    return ProcessConverter(DoclingConverter)


def build_system(
    fleet: FleetConfig,
    db_path: Path,
    collector_token: str,
    deps: Dependencies,
    limits: AgentLimits,
    scheduling: SchedulingConfig | None = None,
    decision_routes: DecisionRoutes | None = None,  # None: the defaults in DecisionRoutes
    triage: TriageConfig | None = None,  # None: the defaults in TriageConfig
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
    knowledge = _knowledge_base(deps.converter, deps.embedder, deps.vector_store)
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
    llm = MeteredLlm(deps.llm, ledger)
    agent = Agent(llm, backend, limits, ledger)
    answerers: dict[Answerer, DecisionModel] = {"rules": RuleDecisions(), "llm": LlmDecisionModel(llm)}
    decisions = decision_chains(decision_routes or DecisionRoutes(), {**answerers, **deps.answerers})
    triage = triage or TriageConfig()
    screening = Triage(decisions, incidents, clock, triage)
    if deps.chat_bot is not None:
        deps.chat_bot.route_with(decisions["routing"], triage.min_confidence)

    def already_told(incident_id: str) -> bool:
        """Whether the agent filed its own message about this incident: the action service delivers it."""
        return any(p.kind == "send_notification" and p.incident_id == incident_id for p in actions.proposals())

    desk = IncidentDesk(
        agent.investigate,
        incidents,
        deps.notifier,
        knowledge,
        screening.screen,
        screening.check,
        agent.learn,
        already_told,
    )
    monitor = Monitor(rules, metrics, nodes, deps.notifier, clock, fleet.defaults.heartbeat_timeout_s)
    planner = BurstPlanner(scheduler, burst, actions)
    investigated = {j.id for j in scheduler.jobs("failed")}  # failures from before this start are not redone

    def check() -> list[Anomaly]:
        busy_since: dict[tuple[str, int], datetime] = {}  # for the rules "while a job runs"
        for job in scheduler.jobs("running"):
            if job.placement and job.placement.node_id and job.started_at:
                for i in job.placement.gpu_indices:
                    gpu = (job.placement.node_id, i)
                    busy_since[gpu] = min(job.started_at, busy_since.get(gpu, job.started_at))
        return monitor.check(busy_since)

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
    return System(create_app(services), tick, decisions)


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


def decision_chains(routes: DecisionRoutes, answerers: Mapping[Answerer, DecisionModel]) -> dict[str, DecisionModel]:
    """One chain per need of `routes`, trying its answerers in the order given. An answerer that isn't configured
    is left out of every chain."""
    return {
        need: FallbackDecisions([answerers[name] for name in order if name in answerers])
        for need, order in routes.model_dump().items()
    }


def answerers_from_env(env: Mapping[str, str], llm: LlmConfig = DEFAULT_LLM) -> dict[Answerer, DecisionModel]:
    """The answerers that need settings: "jev" when JEV_DECISION_MODEL_KEY is set, "ollama" when OLLAMA_URL and
    OLLAMA_MODEL are. build_system adds the others."""
    answerers: dict[Answerer, DecisionModel] = {}
    if key := env.get("JEV_DECISION_MODEL_KEY"):
        answerers["jev"] = JevDecisionModel(key)
    if "OLLAMA_URL" in env and "OLLAMA_MODEL" in env:
        answerers["ollama"] = LlmDecisionModel(_ollama(env, llm))
    return answerers


class ChatBot(Notifier):
    """The chat bot as the rest of the system sees it: a Notifier, plus the loop that reads the chat."""

    def __init__(self, bot: TelegramBot) -> None:
        self._bot = bot

    def route_with(self, router: DecisionModel, min_confidence: float) -> None:
        """Tell questions from rule requests with `router`; see TelegramBot.route_with."""
        self._bot.route_with(router, min_confidence)

    def notify(self, notification: Notification) -> None:
        """Show it in the administrator's chat. Raises NotificationFailed."""
        self._bot.notify(notification)

    def poll(self) -> None:
        """Handle what the administrator typed or pressed since the last poll."""
        self._bot.poll()

    def run(self, stop: Event) -> None:
        """The poll loop, for a thread of its own: until `stop` is set, riding out chat service outages."""
        self._bot.run(stop)


def build_bot(chat: ChatTransport, api: Api, admin_chat_id: int, question_workers: int = 0) -> ChatBot:
    """The chat bot: a client of the control plane's API that also receives its notifications. With
    `question_workers`, questions are answered on that many threads, so a button press isn't held up behind the
    agent; with 0, each is answered before poll returns."""
    if question_workers:
        pool = ThreadPoolExecutor(question_workers, thread_name_prefix="chat-question")
        return ChatBot(TelegramBot(chat, api, admin_chat_id, background=pool.submit))
    return ChatBot(TelegramBot(chat, api, admin_chat_id))


def control_plane_client(api_url: str, limits: AgentLimits) -> httpx.Client:
    """The bot's HTTP client for the control plane at `api_url`. It waits for an answer longer than the agent may
    take to give one, so a slow question gets its answer and not a timeout."""
    return httpx.Client(base_url=api_url, timeout=limits.question.timeout_s + ANSWER_OVERRUN_S)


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


def llm_from_env(env: Mapping[str, str], llm: LlmConfig = DEFAULT_LLM) -> LlmProvider:
    """Every LLM the environment configures, tried in this order for each call: Claude on the Claude subscription
    through the signed-in Claude Code CLI (CLAUDE_CODE_MODEL, optional CLAUDE_CODE_COMMAND), Claude on the API
    (ANTHROPIC_API_KEY, optional ANTHROPIC_MODEL), any OpenAI-compatible API (LLM_MODEL, LLM_API_KEY, optional
    LLM_BASE_URL), then Ollama (OLLAMA_URL, OLLAMA_MODEL). ValueError when none is configured."""
    llms: list[LlmProvider] = []  # each logs its calls under its name, so the logs show which one answered
    if model := env.get("CLAUDE_CODE_MODEL"):
        command = env.get("CLAUDE_CODE_COMMAND") or "claude"
        provider = ClaudeCodeProvider(model, max_output_tokens=llm.max_output_tokens, command=command)
        llms.append(LoggedLlm(f"claude-code {model}", provider))
    if key := env.get("ANTHROPIC_API_KEY"):
        model = env.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL
        llms.append(
            LoggedLlm(f"anthropic {model}", AnthropicProvider(key, model, max_output_tokens=llm.max_output_tokens))
        )
    if env.get("LLM_MODEL") and env.get("LLM_API_KEY"):
        compat = OpenAICompatProvider(
            env["LLM_MODEL"],
            env["LLM_API_KEY"],
            env.get("LLM_BASE_URL") or None,
            max_output_tokens=llm.max_output_tokens,
        )
        llms.append(LoggedLlm(f"openai-compatible {env['LLM_MODEL']}", compat))
    if env.get("OLLAMA_URL") and env.get("OLLAMA_MODEL"):
        llms.append(LoggedLlm(f"ollama {env['OLLAMA_MODEL']}", _ollama(env, llm)))
    if not llms:
        raise ValueError(
            "no LLM configured: set CLAUDE_CODE_MODEL, ANTHROPIC_API_KEY, LLM_MODEL and LLM_API_KEY, "
            "or OLLAMA_URL and OLLAMA_MODEL"
        )
    return llms[0] if len(llms) == 1 else FallbackLlm(llms)


def _ollama(env: Mapping[str, str], llm: LlmConfig) -> OllamaProvider:
    return OllamaProvider(
        env["OLLAMA_URL"], env["OLLAMA_MODEL"], max_output_tokens=llm.max_output_tokens, think=llm.think
    )
