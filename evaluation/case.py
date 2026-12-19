"""One scenario made real: its telemetry replayed into the control plane's stores, and what starts the diagnosis."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from evaluation.scenario import Scenario
from gpuops.agent.tools import Backend
from gpuops.domain.actions import ActionProposal
from gpuops.domain.fleet import FleetConfig
from gpuops.domain.jobs import Job
from gpuops.domain.monitoring import Anomaly
from gpuops.knowledge.knowledge_base import KnowledgeBase

DURATION_S = 15 * 60  # telemetry each scenario records
EVERY_S = 5  # between samples


@dataclass
class Case:
    """What every diagnoser gets: the same stores and the same trigger. `proposals` collects what was proposed."""

    scenario: Scenario
    fleet: FleetConfig
    backend: Backend  # its clock stands still at the end of the scenario
    trigger: Anomaly | Job
    proposals: list[ActionProposal]

    @property
    def now(self) -> datetime:
        return self.backend.clock()


def build_case(scenario: Scenario, fleet: FleetConfig, knowledge: KnowledgeBase, workdir: Path) -> Case:
    """Generates the scenario's telemetry as replay files in `workdir`, replays them into SQLite stores there,
    records the failed job if there is one, and derives node status from the heartbeats. Proposals are only
    recorded: nothing runs."""
    raise NotImplementedError


def ingest_corpus(knowledge: KnowledgeBase, folder: Path) -> list[str]:
    """Ingests every .md file of `folder` as a runbook (or a policy, for files named policy-*), the file's stem as
    its doc id and its first line as its title. Returns the doc ids."""
    raise NotImplementedError


CaseMaker = Callable[[Scenario], Case]
