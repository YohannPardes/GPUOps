"""SQLite implementations of the stores. Each takes the database file; they can share one file."""

from datetime import datetime
from pathlib import Path

from gpuops.domain.actions import ActionProposal, ApprovalStatus
from gpuops.domain.fleet import Node
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Job, JobStatus
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.telemetry import GpuPoint, SystemPoint, TelemetryBatch
from gpuops.storage.base import ActionStore, IncidentStore, JobStore, MetricsStore, NodeStore, RuleStore


class SqliteMetricsStore(MetricsStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def insert(self, batch: TelemetryBatch) -> None:
        raise NotImplementedError

    def latest(self, node_id: str) -> TelemetryBatch | None:
        raise NotImplementedError

    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        raise NotImplementedError

    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        raise NotImplementedError

    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        raise NotImplementedError

    def prune(self, before: datetime) -> int:
        raise NotImplementedError


class SqliteNodeStore(NodeStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def upsert(self, node: Node) -> None:
        raise NotImplementedError

    def get(self, node_id: str) -> Node | None:
        raise NotImplementedError

    def list(self) -> list[Node]:
        raise NotImplementedError


class SqliteJobStore(JobStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def save(self, job: Job) -> None:
        raise NotImplementedError

    def get(self, job_id: str) -> Job | None:
        raise NotImplementedError

    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        raise NotImplementedError


class SqliteIncidentStore(IncidentStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def save(self, report: IncidentReport) -> None:
        raise NotImplementedError

    def get(self, incident_id: str) -> IncidentReport | None:
        raise NotImplementedError

    def list(self, since: datetime | None = None) -> list[IncidentReport]:
        raise NotImplementedError


class SqliteRuleStore(RuleStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def save(self, rule: MonitoringRule) -> None:
        raise NotImplementedError

    def delete(self, rule_id: str) -> None:
        raise NotImplementedError

    def list(self) -> list[MonitoringRule]:
        raise NotImplementedError


class SqliteActionStore(ActionStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def save(self, proposal: ActionProposal) -> None:
        raise NotImplementedError

    def get(self, proposal_id: str) -> ActionProposal | None:
        raise NotImplementedError

    def find_by_key(self, idempotency_key: str) -> ActionProposal | None:
        raise NotImplementedError

    def list(self, statuses: list[ApprovalStatus] | None = None) -> list[ActionProposal]:
        raise NotImplementedError
