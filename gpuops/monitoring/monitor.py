"""One monitoring pass: read recent telemetry, run the rules, alert on what fired."""

from collections.abc import Callable
from datetime import datetime, timedelta

from gpuops.domain.monitoring import Anomaly
from gpuops.domain.notifications import Notification
from gpuops.monitoring.rule_book import RuleBook
from gpuops.monitoring.rule_engine import RuleEngine
from gpuops.notify.base import Notifier
from gpuops.storage.base import MetricsStore


class Monitor:
    def __init__(
        self,
        rules: RuleBook,
        metrics: MetricsStore,
        node_ids: list[str],
        notifier: Notifier,
        clock: Callable[[], datetime],
        engine: RuleEngine | None = None,
    ) -> None:
        self._rules = rules
        self._metrics = metrics
        self._node_ids = node_ids
        self._notifier = notifier
        self._clock = clock
        self._engine = engine or RuleEngine()

    def check(self, busy_nodes: set[str]) -> list[Anomaly]:
        """Runs every rule over each declared node's recent telemetry. Sends a notification for each anomaly
        whose rule's action is "notify"; returns all anomalies, so the caller can investigate the others."""
        now, rules = self._clock(), self._rules.list()
        since = now - timedelta(seconds=max((c.for_s for r in rules for c in r.conditions), default=0))
        telemetry = {}
        for node_id in self._node_ids:
            latest = self._metrics.latest(node_id)
            # A node silent for longer than the window still needs its last batch for the heartbeat age
            telemetry[node_id] = self._metrics.recent(node_id, since) or ([latest] if latest else [])
        anomalies = self._engine.evaluate(rules, telemetry, busy_nodes, now)
        notify = {r.id for r in rules if r.action == "notify"}
        for a in anomalies:
            if a.rule_id in notify:
                self._notifier.notify(alert(a))
        return anomalies


def alert(anomaly: Anomaly) -> Notification:
    seen = ", ".join(f"{metric} = {value:g}" for metric, value in anomaly.observed.items())
    return Notification(
        severity=anomaly.severity,
        title=anomaly.message,
        text=f"Since {anomaly.started_at:%H:%M:%S} UTC: {seen}",
        node_id=anomaly.node_id,
        rule_id=anomaly.rule_id,
    )
