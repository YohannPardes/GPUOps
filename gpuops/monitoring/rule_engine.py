"""Evaluates monitoring rules on recent telemetry. Deterministic, no LLM, no I/O: the caller reads the
telemetry from the MetricsStore and passes it in."""

from datetime import datetime

from gpuops.domain.incidents import Anomaly
from gpuops.domain.rules import MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch


class RuleEngine:
    """Remembers when each rule last fired for each node and GPU, to honour its cooldown."""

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
        raise NotImplementedError
