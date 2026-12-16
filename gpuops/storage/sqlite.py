"""SQLite implementations of the stores. Each takes the database file; they can share one file.

Records are kept whole as JSON in one `records` table, next to the few columns the stores filter on.
Telemetry is kept twice: each batch whole (for latest and recent), and flattened into one row per GPU and
per node (for the bucketed history, which SQL aggregates). Times are stored as Unix seconds.
"""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from gpuops.domain.actions import ActionProposal, ApprovalStatus
from gpuops.domain.fleet import Node
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Job, JobStatus
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.telemetry import GpuPoint, SystemPoint, TelemetryBatch
from gpuops.storage.base import ActionStore, IncidentStore, JobStore, MetricsStore, NodeStore, RuleStore

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    kind TEXT NOT NULL, id TEXT NOT NULL, status TEXT, key TEXT, created_at REAL, data TEXT NOT NULL,
    PRIMARY KEY (kind, id)
);
CREATE INDEX IF NOT EXISTS records_key ON records (kind, key);
CREATE INDEX IF NOT EXISTS records_status ON records (kind, status);
CREATE INDEX IF NOT EXISTS records_created_at ON records (kind, created_at);
CREATE TABLE IF NOT EXISTS batches (node_id TEXT NOT NULL, ts REAL NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS batches_node_ts ON batches (node_id, ts);
CREATE INDEX IF NOT EXISTS batches_ts ON batches (ts);
CREATE TABLE IF NOT EXISTS gpu_samples (
    node_id TEXT NOT NULL, gpu_index INTEGER NOT NULL, ts REAL NOT NULL,
    util REAL, mem_used REAL, temp REAL, power REAL, throttled INTEGER
);
CREATE INDEX IF NOT EXISTS gpu_samples_node_ts ON gpu_samples (node_id, gpu_index, ts);
CREATE INDEX IF NOT EXISTS gpu_samples_ts ON gpu_samples (ts);
CREATE TABLE IF NOT EXISTS system_samples (node_id TEXT NOT NULL, ts REAL NOT NULL, cpu REAL, ram_used REAL);
CREATE INDEX IF NOT EXISTS system_samples_node_ts ON system_samples (node_id, ts);
CREATE INDEX IF NOT EXISTS system_samples_ts ON system_samples (ts);
"""
PRUNE_CHUNK = 5000  # rows deleted per transaction, so telemetry ingest never waits long for a prune


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """A short-lived connection that commits on success. One per call keeps the stores thread-safe.
    A writer waits up to 10 s for another to finish before failing with "database is locked"."""
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA synchronous = NORMAL")  # safe with WAL: a crash can lose the last commits, never corrupt
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _ts(when: datetime) -> float:
    return when.timestamp()


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


class _SqliteStore:
    """Opens the database file, creating it and its tables when missing."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        with _connect(db_path) as conn:
            # Write-ahead logging lets the API read while telemetry is written. It is kept in the file.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)


class _Records[M: BaseModel](_SqliteStore):
    """Whole records of one kind in the shared `records` table."""

    _kind: str
    _model: type[M]

    def _put(
        self,
        record_id: str,
        record: M,
        status: str | None = None,
        key: str | None = None,
        created_at: datetime | None = None,
    ) -> None:
        with _connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?)",
                (self._kind, record_id, status, key, _ts(created_at) if created_at else None, record.model_dump_json()),
            )

    def _get(self, column: str, value: str) -> M | None:
        records = self._select(f"{column} = ?", [value])
        return records[0] if records else None

    def _select(self, where: str = "1", params: list[object] | None = None, order: str = "id") -> list[M]:
        with _connect(self._db_path) as conn:
            rows = conn.execute(
                f"SELECT data FROM records WHERE kind = ? AND {where} ORDER BY {order}", [self._kind, *(params or [])]
            ).fetchall()
        return [self._model.model_validate_json(data) for (data,) in rows]

    def _with_status(self, statuses: Sequence[str] | None) -> list[M]:
        if statuses is None:
            return self._select()
        return self._select(f"status IN ({','.join('?' * len(statuses))})", list(statuses))


class SqliteMetricsStore(_SqliteStore, MetricsStore):
    """Telemetry in the `batches`, `gpu_samples` and `system_samples` tables."""

    def insert(self, batch: TelemetryBatch) -> None:
        ts = _ts(batch.collected_at)
        with _connect(self._db_path) as conn:
            conn.execute("INSERT INTO batches VALUES (?, ?, ?)", (batch.node_id, ts, batch.model_dump_json()))
            conn.executemany(
                "INSERT INTO gpu_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (batch.node_id, g.index, ts, g.utilization_pct, g.memory_used_mb, g.temperature_c, g.power_w,
                     bool(g.throttle_reasons))
                    for g in batch.gpus
                ],
            )  # fmt: skip
            conn.execute(
                "INSERT INTO system_samples VALUES (?, ?, ?, ?)",
                (batch.node_id, ts, batch.system.cpu_pct, batch.system.ram_used_mb),
            )

    def latest(self, node_id: str) -> TelemetryBatch | None:
        batches = self._batches("node_id = ? ORDER BY ts DESC LIMIT 1", node_id)
        return batches[0] if batches else None

    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        return self._batches("node_id = ? AND ts >= ? ORDER BY ts", node_id, _ts(since))

    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        rows = self._buckets(
            "AVG(util), AVG(mem_used), MAX(mem_used), AVG(temp), MAX(temp), AVG(power), MAX(throttled)",
            "gpu_samples",
            "node_id = ? AND gpu_index = ?",
            [node_id, gpu_index],
            since,
            until,
            step_s,
        )
        return [
            GpuPoint(
                ts=_dt(b), utilization_pct=u, memory_used_mb=m, memory_used_max_mb=m_max, temperature_c=t,
                temperature_max_c=t_max, power_w=p, throttled=bool(thr),
            )
            for b, u, m, m_max, t, t_max, p, thr in rows
        ]  # fmt: skip

    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        rows = self._buckets(
            "AVG(cpu), MAX(cpu), AVG(ram_used)", "system_samples", "node_id = ?", [node_id], since, until, step_s
        )
        return [SystemPoint(ts=_dt(b), cpu_pct=c, cpu_max_pct=c_max, ram_used_mb=r) for b, c, c_max, r in rows]

    def prune(self, before: datetime) -> int:
        deleted = self._delete_before("batches", before)
        self._delete_before("gpu_samples", before)
        self._delete_before("system_samples", before)
        return deleted

    def _delete_before(self, table: str, before: datetime) -> int:
        """Delete the table's rows older than `before`, PRUNE_CHUNK rows per transaction. Returns how many."""
        total = 0
        while True:
            with _connect(self._db_path) as conn:
                deleted = conn.execute(
                    f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE ts < ? LIMIT ?)",
                    (_ts(before), PRUNE_CHUNK),
                ).rowcount
            total += deleted
            if deleted < PRUNE_CHUNK:
                return total

    def _batches(self, where: str, *params: object) -> list[TelemetryBatch]:
        with _connect(self._db_path) as conn:
            rows = conn.execute(f"SELECT data FROM batches WHERE {where}", params).fetchall()
        return [TelemetryBatch.model_validate_json(data) for (data,) in rows]

    def _buckets(
        self,
        aggregates: str,
        table: str,
        where: str,
        params: list[object],
        since: datetime,
        until: datetime,
        step_s: int,
    ) -> list[tuple[float, ...]]:
        """Rows of (bucket start, *aggregates). Buckets are step_s wide, aligned on `since`; empty ones don't appear."""
        start = _ts(since)
        bucket = "(? + CAST((ts - ?) / ? AS INTEGER) * ?)"
        with _connect(self._db_path) as conn:
            return conn.execute(
                f"SELECT {bucket} AS bucket, {aggregates} FROM {table} "
                f"WHERE {where} AND ts BETWEEN ? AND ? GROUP BY bucket ORDER BY bucket",
                [start, start, step_s, step_s, *params, start, _ts(until)],
            ).fetchall()


class SqliteNodeStore(_Records[Node], NodeStore):
    _kind, _model = "node", Node

    def upsert(self, node: Node) -> None:
        self._put(node.id, node)

    def get(self, node_id: str) -> Node | None:
        return self._get("id", node_id)

    def list(self) -> list[Node]:
        return self._select()


class SqliteJobStore(_Records[Job], JobStore):
    _kind, _model = "job", Job

    def save(self, job: Job) -> None:
        self._put(job.id, job, status=job.status)

    def get(self, job_id: str) -> Job | None:
        return self._get("id", job_id)

    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        return self._with_status(statuses)


class SqliteIncidentStore(_Records[IncidentReport], IncidentStore):
    _kind, _model = "incident", IncidentReport

    def save(self, report: IncidentReport) -> None:
        self._put(report.incident_id, report, created_at=report.created_at)

    def get(self, incident_id: str) -> IncidentReport | None:
        return self._get("id", incident_id)

    def list(self, since: datetime | None = None) -> list[IncidentReport]:
        newest_first = "created_at DESC"
        if since is None:
            return self._select(order=newest_first)
        return self._select("created_at >= ?", [_ts(since)], order=newest_first)


class SqliteRuleStore(_Records[MonitoringRule], RuleStore):
    _kind, _model = "rule", MonitoringRule

    def save(self, rule: MonitoringRule) -> None:
        self._put(rule.id, rule)

    def delete(self, rule_id: str) -> None:
        with _connect(self._db_path) as conn:
            conn.execute("DELETE FROM records WHERE kind = ? AND id = ?", (self._kind, rule_id))

    def list(self) -> list[MonitoringRule]:
        return self._select()


class SqliteActionStore(_Records[ActionProposal], ActionStore):
    _kind, _model = "action", ActionProposal

    def save(self, proposal: ActionProposal) -> None:
        self._put(proposal.id, proposal, status=proposal.status, key=proposal.idempotency_key)

    def get(self, proposal_id: str) -> ActionProposal | None:
        return self._get("id", proposal_id)

    def find_by_key(self, idempotency_key: str) -> ActionProposal | None:
        return self._get("key", idempotency_key)

    def list(self, statuses: list[ApprovalStatus] | None = None) -> list[ActionProposal]:
        return self._with_status(statuses)
