"""Storage interfaces, one per kind of record. The SQLite implementations are in storage/sqlite.py.
save and upsert replace a record with the same id. Lists come in no particular order unless a docstring says so.
Times are compared as instants: a record saved at 12:00+02:00 is found by since=10:00 UTC."""

from abc import ABC, abstractmethod
from datetime import datetime

from gpuops.domain.actions import ActionProposal, ApprovalStatus
from gpuops.domain.fleet import Node
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Job, JobStatus
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.telemetry import GpuPoint, SystemPoint, TelemetryBatch


class MetricsStore(ABC):
    """Telemetry: raw batches for the rule engine, and bucketed history for the agent and the API."""

    @abstractmethod
    def insert(self, batch: TelemetryBatch) -> None:
        """Keep the batch under its node and collected_at."""

    @abstractmethod
    def latest(self, node_id: str) -> TelemetryBatch | None:
        """The newest batch received from the node."""

    @abstractmethod
    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        """Raw batches collected at or after `since`, oldest first. What the rule engine reads."""

    @abstractmethod
    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        """Samples of one GPU in [since, until] grouped into buckets of step_s seconds, oldest first.
        Each point holds the bucket's averages and maxima; empty buckets are left out."""

    @abstractmethod
    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        """The node's CPU and RAM in [since, until], bucketed like gpu_history."""

    @abstractmethod
    def prune(self, before: datetime) -> int:
        """Delete telemetry collected before `before`, history included. Returns how many batches were deleted."""


class NodeStore(ABC):
    """The nodes the control plane knows: those of fleet.yaml and the rented cloud ones, with their status."""

    @abstractmethod
    def upsert(self, node: Node) -> None: ...

    @abstractmethod
    def get(self, node_id: str) -> Node | None:
        """None for an unknown id, like every get and find of these stores."""

    @abstractmethod
    def list(self) -> list[Node]: ...


class JobStore(ABC):
    """Every job ever submitted, whatever its status."""

    @abstractmethod
    def save(self, job: Job) -> None: ...

    @abstractmethod
    def get(self, job_id: str) -> Job | None: ...

    @abstractmethod
    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        """The jobs in any of `statuses`, or all of them for None. An empty list matches nothing."""


class IncidentStore(ABC):
    """Incident reports, kept whole."""

    @abstractmethod
    def save(self, report: IncidentReport) -> None: ...

    @abstractmethod
    def get(self, incident_id: str) -> IncidentReport | None: ...

    @abstractmethod
    def list(self, since: datetime | None = None) -> list[IncidentReport]:
        """Newest first, by created_at. Reports without created_at come last, and are left out when since is given."""


class RuleStore(ABC):
    """The user's monitoring rules. Built-in rules come from fleet.yaml and are not stored."""

    @abstractmethod
    def save(self, rule: MonitoringRule) -> None: ...

    @abstractmethod
    def delete(self, rule_id: str) -> None:
        """Does nothing for an unknown id."""

    @abstractmethod
    def list(self) -> list[MonitoringRule]: ...


class ActionStore(ABC):
    """Action proposals and their approval status."""

    @abstractmethod
    def save(self, proposal: ActionProposal) -> None: ...

    @abstractmethod
    def get(self, proposal_id: str) -> ActionProposal | None: ...

    @abstractmethod
    def find_by_key(self, idempotency_key: str) -> ActionProposal | None:
        """The proposal filed under this key. The ActionService files at most one proposal per key."""

    @abstractmethod
    def list(self, statuses: list[ApprovalStatus] | None = None) -> list[ActionProposal]:
        """The proposals in any of `statuses`, or all of them for None. An empty list matches nothing."""
