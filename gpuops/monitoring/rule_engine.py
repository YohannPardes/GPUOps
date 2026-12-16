"""Evaluates monitoring rules on recent telemetry. Deterministic, no LLM, no I/O: the caller reads the
telemetry from the MetricsStore and passes it in."""

import operator
from collections.abc import Callable
from datetime import datetime, timedelta

from gpuops.domain.monitoring import Anomaly, Condition, Metric, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch

OPS: dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
NODE_METRICS = {"cpu_pct", "ram_used_pct", "node_heartbeat_age_s"}  # everything else is per GPU


def read(metric: Metric, batch: TelemetryBatch, gpu_index: int | None) -> float | None:
    """The metric's value in one batch, or None if that GPU isn't in it."""
    if metric == "cpu_pct":
        return batch.system.cpu_pct
    if metric == "ram_used_pct":
        return 100 * batch.system.ram_used_mb / batch.system.ram_total_mb
    gpu = next((g for g in batch.gpus if g.index == gpu_index), None)
    if gpu is None:
        return None
    return {
        "gpu_utilization_pct": gpu.utilization_pct,
        "gpu_memory_used_pct": 100 * gpu.memory_used_mb / gpu.memory_total_mb,
        "gpu_temperature_c": gpu.temperature_c,
        "gpu_power_w": gpu.power_w,
        "gpu_throttled": float(bool(gpu.throttle_reasons)),
    }[metric]


def holds(c: Condition, batches: list[TelemetryBatch], gpu_index: int | None, now: datetime) -> float | None:
    """The latest observed value if the condition held over its whole window, else None."""
    if c.metric == "node_heartbeat_age_s":  # measured now, not per sample
        age = (now - batches[-1].collected_at).total_seconds() if batches else float("inf")
        return age if OPS[c.op](age, c.threshold) else None
    start = now - timedelta(seconds=c.for_s)
    if not batches or batches[0].collected_at > start:
        return None  # history doesn't reach back to the start of the window
    window = [b for b in batches if b.collected_at >= start] or batches[-1:]  # for_s 0: the latest sample
    values = [read(c.metric, b, gpu_index) for b in window]
    if all(v is not None and OPS[c.op](v, c.threshold) for v in values):
        return values[-1]
    return None


class RuleEngine:
    """Remembers when each rule last fired for each node and GPU, to honour its cooldown."""

    def __init__(self) -> None:
        self._last_fired: dict[tuple[str, str, int | None], datetime] = {}

    def evaluate(
        self,
        rules: list[MonitoringRule],
        telemetry: dict[str, list[TelemetryBatch]],
        busy_nodes: set[str],
        now: datetime,
    ) -> list[Anomaly]:
        """One anomaly per rule and per (node, GPU) where every condition held on every sample of its last
        for_s seconds, with samples covering that window. `telemetry` maps each node to its recent batches,
        oldest first (an empty list means the node is declared but silent). `busy_nodes` run a job now,
        for rules with only_while_job_running. A rule that fired doesn't fire again for the same node and
        GPU until its cooldown has passed."""
        anomalies = []
        for rule in rules:
            for node_id, batches in telemetry.items():
                if rule.node_id not in (None, node_id) or (rule.only_while_job_running and node_id not in busy_nodes):
                    continue
                for gpu_index in self._targets(rule, batches):
                    anomaly = self._check(rule, node_id, gpu_index, batches, now)
                    if anomaly:
                        anomalies.append(anomaly)
        return anomalies

    @staticmethod
    def _targets(rule: MonitoringRule, batches: list[TelemetryBatch]) -> list[int | None]:
        """None for a rule only about the node; otherwise each GPU in the latest batch the rule covers."""
        if all(c.metric in NODE_METRICS for c in rule.conditions):
            return [None]
        gpus = [g.index for g in batches[-1].gpus] if batches else []
        return [i for i in gpus if rule.gpu_index in (None, i)]

    def _check(
        self, rule: MonitoringRule, node_id: str, gpu_index: int | None, batches: list[TelemetryBatch], now: datetime
    ) -> Anomaly | None:
        key = (rule.id, node_id, gpu_index)
        last = self._last_fired.get(key)
        if last and (now - last).total_seconds() < rule.cooldown_s:
            return None
        observed = {}
        for c in rule.conditions:
            value = holds(c, batches, gpu_index, now)
            if value is None:
                return None
            observed[c.metric] = value
        self._last_fired[key] = now
        where = node_id if gpu_index is None else f"{node_id} GPU {gpu_index}"
        return Anomaly(
            rule_id=rule.id,
            node_id=node_id,
            gpu_index=gpu_index,
            severity=rule.severity,
            started_at=now - timedelta(seconds=max(c.for_s for c in rule.conditions)),
            message=f"{rule.name} on {where}",
            observed=observed,
        )
