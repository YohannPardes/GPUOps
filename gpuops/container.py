"""Composition root: the only module that picks implementations and wires them together.

Production uses build_system with real implementations chosen from config; tests pass fakes.
Background loops call System.tick on a timer; tests call it directly so every run is deterministic.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from gpuops.decisions.base import DecisionModel
from gpuops.domain.agent import AgentLimits
from gpuops.domain.decisions import Answerer, DecisionRoutes
from gpuops.domain.fleet import FleetConfig, NodeConfig
from gpuops.domain.jobs import SchedulingConfig
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.vector_store import VectorStore
from gpuops.llm.base import LlmProvider
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops.notify.base import Notifier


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


def telemetry_source(node: NodeConfig, clock: Callable[[], datetime]) -> TelemetrySource:
    """The source a node agent samples, picked by the node's `source` in fleet.yaml."""
    raise NotImplementedError
