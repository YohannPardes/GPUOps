"""One scenario made real: its telemetry replayed into the control plane's stores, and what starts the diagnosis."""

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

from evaluation.generator import generate, write_jsonl
from evaluation.scenario import NodeLoad, Scenario
from gpuops.actions.policy import permission_for
from gpuops.agent.tools import Backend
from gpuops.domain.actions import Action, ActionProposal
from gpuops.domain.fleet import FleetConfig
from gpuops.domain.jobs import Job, JobSpec, Placement, SchedulingConfig
from gpuops.domain.knowledge import DocKind, DocMetadata
from gpuops.domain.monitoring import Anomaly
from gpuops.fleet.cloud.burst import CloudBurst
from gpuops.fleet.cloud.simulated import SimulatedProvider
from gpuops.fleet.state import FleetState
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.node_agent.sources.replay import ReplaySource
from gpuops.scheduler.placement import BestFitPlacement
from gpuops.scheduler.scheduler import Scheduler
from gpuops.storage.sqlite import SqliteJobStore, SqliteMetricsStore, SqliteNodeStore

DURATION_S = 15 * 60  # telemetry each scenario records
EVERY_S = 5  # between samples
END = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)  # every scenario ends at this instant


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


def record_telemetry(scenario: Scenario, fleet: FleetConfig, workdir: Path) -> Path:
    """Generates every node's telemetry for the scenario as replay files in `workdir`, and replays them into a
    SQLite file there, as the node agents would have pushed them. Returns that file."""
    db = workdir / "telemetry.db"
    metrics = SqliteMetricsStore(db)
    loads = {load.node_id: load for load in scenario.loads}
    for node in fleet.nodes:
        batches = generate(
            loads.get(node.id, NodeLoad(node_id=node.id)), node, fleet.gpu_models, END, DURATION_S, EVERY_S
        )
        replay = workdir / f"{node.id}.jsonl"
        write_jsonl(batches, replay)
        source = ReplaySource(replay, node.id)
        for batch in iter(source.sample, None):
            metrics.insert(batch)
        source.close()
    return db


def build_case(
    scenario: Scenario, fleet: FleetConfig, knowledge: KnowledgeBase, telemetry: Path, workdir: Path
) -> Case:
    """A fresh case in `workdir`: a copy of the scenario's recorded telemetry, the failed job if there is one, and
    node status derived from the heartbeats. Proposals are only recorded: nothing runs."""
    db = workdir / "gpuops.db"
    shutil.copyfile(telemetry, db)
    metrics, nodes, jobs = SqliteMetricsStore(db), SqliteNodeStore(db), SqliteJobStore(db)

    def clock() -> datetime:
        return END

    state = FleetState(fleet, nodes, metrics, clock)
    state.refresh()  # online or offline from the last heartbeat
    ids = count()
    scheduler = Scheduler(jobs, BestFitPlacement(SchedulingConfig()), clock, lambda: f"job-{next(ids)}")
    providers = {"simulated": SimulatedProvider(fleet.cloud.providers["simulated"].offers, fleet.gpu_models)}
    proposals: list[ActionProposal] = []

    def propose(action: Action, reason: str, incident_id: str | None) -> ActionProposal:
        proposal = ActionProposal(
            id=f"act-{len(proposals) + 1}",
            action=action,
            reason=reason,
            incident_id=incident_id,
            permission=permission_for(action.kind),
            status="pending",
            idempotency_key=f"{action.kind}-{len(proposals)}",
            created_at=END,
        )
        proposals.append(proposal)
        return proposal

    backend = Backend(
        metrics=metrics,
        nodes=nodes,
        jobs=jobs,
        knowledge=knowledge,
        cloud_offers=CloudBurst(providers, fleet.cloud, nodes).offers,
        estimate=lambda spec: scheduler.estimate(spec, state.gpu_states(), fleet.defaults.vram_reserve_gb),
        propose=propose,
        clock=clock,
    )
    return Case(scenario, fleet, backend, _trigger(scenario, jobs), proposals)


def _trigger(scenario: Scenario, jobs: SqliteJobStore) -> Anomaly | Job:
    """The scenario's alert as an anomaly, or its failed job, saved where the agent's tools find it."""
    if (alert := scenario.alert) is not None:
        return Anomaly(**alert.model_dump(), started_at=END)
    failed = scenario.failed_job
    assert failed is not None  # a Scenario has exactly one trigger
    started = END - timedelta(seconds=DURATION_S)
    job = Job(
        id=f"job-{scenario.id}",
        spec=JobSpec(
            name=failed.name, command=["python", f"{failed.name}.py"], estimated_vram_gb=failed.estimated_vram_gb
        ),
        status="failed",
        placement=Placement(decision="run", node_id=failed.node_id, gpu_indices=[failed.gpu_index], reason="fit"),
        submitted_at=started,
        started_at=started,
        finished_at=END,
        exit_code=failed.exit_code,
        log_tail=failed.log_tail,
    )
    jobs.save(job)
    return job


def ingest_corpus(knowledge: KnowledgeBase, folder: Path, kind: DocKind | None = None) -> list[str]:
    """Ingests every .md file of `folder` as a runbook (or a policy, for files named policy-*), or all as `kind`
    when given, the file's stem as its doc id and its first line as its title. Returns the doc ids."""
    ids = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_kind = kind or ("policy" if path.stem.startswith("policy-") else "runbook")
        source = "gpuops-agent" if doc_kind == "lesson" else "internal"  # lessons are LLM-made, not facts
        meta = DocMetadata(doc_id=path.stem, kind=doc_kind, source=source, title=text.splitlines()[0])
        knowledge.ingest(text.encode(), "text/plain", meta)
        ids.append(path.stem)
    return ids


CaseMaker = Callable[[Scenario], Case]


def case_maker(fleet: FleetConfig, knowledge: KnowledgeBase, root: Path) -> CaseMaker:
    """Makes fresh cases in folders under `root`, recording each scenario's telemetry only once."""
    recorded: dict[str, Path] = {}
    made = count()

    def make(scenario: Scenario) -> Case:
        if scenario.id not in recorded:
            (folder := root / f"telemetry-{scenario.id}").mkdir(parents=True)
            recorded[scenario.id] = record_telemetry(scenario, fleet, folder)
        (workdir := root / f"case-{next(made)}").mkdir()
        return build_case(scenario, fleet, knowledge, recorded[scenario.id], workdir)

    return make
