"""Composition root: the only module that picks implementations and wires them together.

Production uses build_system with real implementations chosen from config; tests pass fakes.
Background loops call System.tick on a timer; tests call it directly so every run is deterministic.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from gpuops.decisions.base import DecisionModel
from gpuops.domain.agent import AgentLimits
from gpuops.domain.decisions import Answerer, DecisionRoutes
from gpuops.domain.fleet import FleetConfig, NodeConfig
from gpuops.domain.jobs import SchedulingConfig
from gpuops.domain.notifications import Notification
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.vector_store import VectorStore
from gpuops.llm.base import LlmProvider
from gpuops.llm.ollama import OllamaProvider
from gpuops.llm.openai_compat import OpenAICompatProvider
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops.node_agent.sources.nvml import NvmlSource
from gpuops.node_agent.sources.replay import ReplaySource
from gpuops.node_agent.sources.ssh import SshSource, ssh_runner
from gpuops.notify.base import Notifier
from gpuops.telegram.bot import Api, TelegramBot
from gpuops.telegram.transport import ChatTransport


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
    limits: AgentLimits | None = None,
    scheduling: SchedulingConfig | None = None,
    decision_routes: DecisionRoutes | None = None,  # None: the defaults in DecisionRoutes
) -> System:
    raise NotImplementedError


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
