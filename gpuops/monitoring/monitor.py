"""One monitoring pass: read recent telemetry, run the rules, alert on what fired."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.monitoring import Anomaly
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
        raise NotImplementedError
