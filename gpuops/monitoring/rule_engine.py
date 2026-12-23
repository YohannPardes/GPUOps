"""Evaluates monitoring rules on recent telemetry. Deterministic, no LLM, no I/O: the caller reads the
telemetry from the MetricsStore and passes it in."""

import math
import operator
from bisect import bisect_right
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from itertools import pairwise

from gpuops.domain.monitoring import Anomaly, Condition, Metric, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch

OPS: dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
NODE_METRICS = {"cpu_pct", "ram_used_pct", "node_heartbeat_age_s"}  # everything else is per GPU
HEARTBEAT: Metric = "node_heartbeat_age_s"

Key = tuple[str, str, int | None]  # rule, node, GPU


def read(metric: Metric, batch: TelemetryBatch, gpu_index: int | None) -> float | None:
    """The metric's value in one batch, or None if that GPU isn't in it."""
    if metric == "cpu_pct":
        return batch.system.cpu_pct
    if metric == "ram_used_pct":
        return 100 * batch.system.ram_used_mb / batch.system.ram_total_mb
    gpu = next((g for g in batch.gpus if g.index == gpu_index), None)
    if gpu is None:
        return None
    match metric:
        case "gpu_utilization_pct":
            return gpu.utilization_pct
        case "gpu_memory_used_pct":
            return 100 * gpu.memory_used_mb / gpu.memory_total_mb
        case "gpu_temperature_c":
            return gpu.temperature_c
        case "gpu_power_w":
            return gpu.power_w
        case _:  # gpu_throttled
            return float(bool(gpu.throttle_reasons))


def window(batches: list[TelemetryBatch], start: datetime, now: datetime, max_gap_s: float) -> list[TelemetryBatch]:
    """The samples covering [start, now]: the last one at or before `start` (its value held until the next),
    then every later one. Empty if the history doesn't reach back to `start`, or has a gap longer than
    max_gap_s, including between the latest sample and now."""
    first = bisect_right(batches, start, key=lambda b: b.collected_at) - 1
    if first < 0:
        return []
    covered = batches[first:]
    times = [b.collected_at for b in covered] + [now]
    if any((later - earlier).total_seconds() > max_gap_s for earlier, later in pairwise(times)):
        return []
    return covered


class RuleEngine:
    """Fires a rule once when its conditions start to hold on a node or GPU, and not again while they keep
    holding. If they stop and come back, it fires again, but not sooner than the rule's cooldown."""

    def __init__(self, max_gap_s: float) -> None:
        self._max_gap_s = max_gap_s  # samples further apart than this are a gap: the window isn't covered
        self._last_fired: dict[Key, datetime] = {}
        self._firing: set[Key] = set()  # held at the last evaluation, and reported

    def evaluate(
        self,
        rules: list[MonitoringRule],
        telemetry: dict[str, list[TelemetryBatch]],
        busy_since: Mapping[tuple[str, int], datetime],
        now: datetime,
    ) -> list[Anomaly]:
        """One anomaly per rule and per (node, GPU) whose every condition just started to hold on every sample
        of its last for_s seconds. `telemetry` maps each node to its recent batches, oldest first (an empty list
        means the node is declared but silent). `busy_since` is when each (node, GPU) running a job
        started to, for rules with only_while_job_running: they only count from then on, not the idle time before.
        A rule only about the node counts it busy since the first of its GPUs was."""
        anomalies, firing = [], set()
        for rule in rules:
            for node_id, batches in telemetry.items():
                if rule.node_id not in (None, node_id):
                    continue
                for gpu_index in self._targets(rule, batches):
                    if rule.only_while_job_running:
                        since = self._busy_since(node_id, gpu_index, busy_since)
                        if since is None or (now - since).total_seconds() < max(c.for_s for c in rule.conditions):
                            continue
                    key = (rule.id, node_id, gpu_index)
                    observed = self._observe(rule, batches, gpu_index, now)
                    if observed is None:
                        continue
                    if key in self._firing:  # still the same episode: already reported
                        firing.add(key)
                        continue
                    last = self._last_fired.get(key)
                    if last and (now - last).total_seconds() < rule.cooldown_s:
                        continue  # came back too soon; it fires once the cooldown has passed
                    firing.add(key)
                    self._last_fired[key] = now
                    anomalies.append(self._anomaly(rule, node_id, gpu_index, observed, now))
        self._firing = firing
        ids = {r.id for r in rules}  # forget deleted rules
        self._last_fired = {k: t for k, t in self._last_fired.items() if k[0] in ids}
        return anomalies

    @staticmethod
    def _targets(rule: MonitoringRule, batches: list[TelemetryBatch]) -> list[int | None]:
        """None for a rule only about the node; otherwise each GPU in the latest batch the rule covers."""
        if all(c.metric in NODE_METRICS for c in rule.conditions):
            return [None]
        gpus = [g.index for g in batches[-1].gpus] if batches else []
        return [i for i in gpus if rule.gpu_index in (None, i)]

    @staticmethod
    def _busy_since(
        node_id: str, gpu_index: int | None, busy_since: Mapping[tuple[str, int], datetime]
    ) -> datetime | None:
        """Since when a job runs on that GPU, or on any GPU of the node for a rule only about the node."""
        if gpu_index is None:
            return min((since for (node, _), since in busy_since.items() if node == node_id), default=None)
        return busy_since.get((node_id, gpu_index))

    def _observe(
        self, rule: MonitoringRule, batches: list[TelemetryBatch], gpu_index: int | None, now: datetime
    ) -> dict[str, float] | None:
        """The latest value of each condition's metric if they all held, else None."""
        observed: dict[str, float] = {}
        for c in rule.conditions:
            value = self._holds(c, batches, gpu_index, now)
            if value is None:
                return None
            observed[c.metric] = value
        return observed

    def _holds(self, c: Condition, batches: list[TelemetryBatch], gpu_index: int | None, now: datetime) -> float | None:
        """The latest value if the condition held over its whole, covered window, else None."""
        if c.metric == HEARTBEAT:  # measured now, not per sample
            age = (now - batches[-1].collected_at).total_seconds() if batches else math.inf
            return age if OPS[c.op](age, c.threshold) else None
        samples = window(batches, now - timedelta(seconds=c.for_s), now, self._max_gap_s)
        values = [read(c.metric, b, gpu_index) for b in samples]
        if values and all(v is not None and OPS[c.op](v, c.threshold) for v in values):
            return values[-1]
        return None

    @staticmethod
    def _anomaly(
        rule: MonitoringRule, node_id: str, gpu_index: int | None, observed: dict[str, float], now: datetime
    ) -> Anomaly:
        # How long it has held: the longest window, or for a silent node, how long since it was last heard
        held_s = max(
            observed[c.metric] if c.metric == HEARTBEAT and math.isfinite(observed[c.metric]) else c.for_s
            for c in rule.conditions
        )
        where = node_id if gpu_index is None else f"{node_id} GPU {gpu_index}"
        return Anomaly(
            rule_id=rule.id,
            node_id=node_id,
            gpu_index=gpu_index,
            severity=rule.severity,
            started_at=now - timedelta(seconds=held_s),
            message=f"{rule.name} on {where}",
            observed=observed,
        )
