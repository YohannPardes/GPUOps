"""One monitoring pass: read recent telemetry, run the rules, alert on what fired."""

import logging
from bisect import bisect_right
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta

from gpuops.domain.monitoring import Anomaly, MonitoringRule
from gpuops.domain.notifications import Notification
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.monitoring.rule_book import RuleBook
from gpuops.monitoring.rule_engine import RuleEngine
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.storage.base import MetricsStore, NodeStore

log = logging.getLogger(__name__)
NOT_REPORTING = {"provisioning", "stopped"}  # nodes not expected to send telemetry


class Monitor:
    """Keeps each node's recent telemetry in memory, so a pass only reads what arrived since the last one."""

    def __init__(
        self,
        rules: RuleBook,
        metrics: MetricsStore,
        nodes: NodeStore,
        notifier: Notifier,
        clock: Callable[[], datetime],
        max_gap_s: float,
    ) -> None:
        """max_gap_s: samples further apart than this are a gap, e.g. the fleet's heartbeat timeout."""
        self._rules = rules
        self._metrics = metrics
        self._nodes = nodes
        self._notifier = notifier
        self._clock = clock
        self._max_gap_s = max_gap_s
        self._engine = RuleEngine(max_gap_s)
        self._history: dict[str, list[TelemetryBatch]] = {}  # per node, oldest first
        self._reach_s = 0.0  # how far back the history goes

    def check(self, busy_since: Mapping[tuple[str, int], datetime]) -> list[Anomaly]:
        """Runs every rule over each reporting node's recent telemetry; `busy_since` is when each GPU running a job
        started to. Sends a notification for each anomaly
        whose rule's action is "notify"; returns all anomalies, so the caller can investigate the others.
        A notification that fails is logged and doesn't stop the others."""
        now, rules = self._clock(), self._rules.list()
        self._set_reach(rules)
        nodes = [n.id for n in self._nodes.list() if n.status not in NOT_REPORTING]
        telemetry = {node_id: self._read(node_id, now) for node_id in nodes}
        anomalies = self._engine.evaluate(rules, telemetry, busy_since, now)
        notify = {r.id for r in rules if r.action == "notify"}
        for a in anomalies:
            if a.rule_id in notify:
                try:
                    self._notifier.notify(alert(a))
                except NotificationFailed:
                    log.exception("alert for rule %s on %s not delivered", a.rule_id, a.node_id)
        return anomalies

    def _set_reach(self, rules: list[MonitoringRule]) -> None:
        """The longest window plus one gap, so the sample anchoring a window's start is held too. If a new rule
        looks further back, the history is read again from the store."""
        reach = max((c.for_s for r in rules for c in r.conditions), default=0) + self._max_gap_s
        if reach > self._reach_s:
            self._history.clear()
        self._reach_s = reach

    def _read(self, node_id: str, now: datetime) -> list[TelemetryBatch]:
        """The node's batches within the reach, oldest first: what was held plus what arrived since."""
        held = self._history.get(node_id, [])
        if held:
            last = held[-1].collected_at
            held = held + [b for b in self._metrics.recent(node_id, last) if b.collected_at > last]
        else:
            held = self._metrics.recent(node_id, now - timedelta(seconds=self._reach_s))
            if not held and (latest := self._metrics.latest(node_id)):
                held = [latest]  # silent for longer than the reach: its last batch still dates the heartbeat
        # Drop what's older than the reach, but always keep the newest sample for the heartbeat
        start = now - timedelta(seconds=self._reach_s)
        first = max(bisect_right(held, start, key=lambda b: b.collected_at) - 1, 0)
        self._history[node_id] = held = held[first:]
        return held


def alert(anomaly: Anomaly) -> Notification:
    """The notification for an anomaly: what fired where, since when, and the values seen."""
    seen = ", ".join(f"{metric} = {value:g}" for metric, value in anomaly.observed.items())
    return Notification(
        severity=anomaly.severity,
        title=anomaly.message,
        text=f"Since {anomaly.started_at:%H:%M:%S %Z}: {seen}",
        node_id=anomaly.node_id,
        rule_id=anomaly.rule_id,
    )
