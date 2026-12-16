"""The fleet as it is right now: which nodes exist, whether they report, and what their GPUs hold.

The one place that joins fleet.yaml, the rented cloud nodes in the NodeStore and the latest telemetry. Telemetry is
checked against the fleet in memory, and node status is derived from when each node was last heard from, by the
control plane's clock: a node's own clock may drift.
"""

from collections.abc import Callable
from datetime import datetime, timedelta

from gpuops.domain.fleet import FleetConfig, GpuState, GpuView, Node, NodeStatus, NodeView
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.storage.base import MetricsStore, NodeStore


class UnknownNode(LookupError):
    """The node, or one of its GPUs, is neither declared in fleet.yaml nor rented."""


MB_PER_GB = 1024


class FleetState:
    def __init__(
        self, fleet: FleetConfig, nodes: NodeStore, metrics: MetricsStore, clock: Callable[[], datetime]
    ) -> None:
        """Records every enabled node of fleet.yaml in the NodeStore, and picks up when each node last reported."""
        self._fleet = fleet
        self._nodes = nodes
        self._metrics = metrics
        self._clock = clock
        self._timeout = timedelta(seconds=fleet.defaults.heartbeat_timeout_s)
        self._declared = [n.id for n in fleet.nodes if n.enabled]
        # GPU indices of the nodes that may report: declared ones from config, rented ones added on first report
        self._gpus = {n.id: {g.index for g in n.gpus} for n in fleet.nodes if n.enabled}
        for config in fleet.nodes:
            if config.enabled:
                stored = nodes.get(config.id)
                status: NodeStatus = stored.status if stored else "offline"
                nodes.upsert(Node(id=config.id, kind=config.kind, status=status, gpus=config.gpus))
        # When each node was last heard from, kept in memory so ingest never reads the database.
        self._last_seen: dict[str, datetime] = {}
        self._released: set[str] = set()  # nodes whose last sample predates a job leaving them
        for node in nodes.list():
            if latest := metrics.latest(node.id):
                self._last_seen[node.id] = latest.collected_at

    def accept(self, batch: TelemetryBatch) -> None:
        """Store a node's sample, stamped with the time it arrived. UnknownNode if the node is disabled, undeclared
        and not rented, or reports a GPU it doesn't have."""
        gpus = self._gpus.get(batch.node_id)
        if gpus is None and (rented := self._nodes.get(batch.node_id)) and rented.kind == "cloud":
            gpus = self._gpus[rented.id] = {g.index for g in rented.gpus}
        if gpus is None or {g.index for g in batch.gpus} - gpus:
            raise UnknownNode(batch.node_id)
        now = self._clock()
        self._metrics.insert(batch.model_copy(update={"collected_at": now}))
        self._last_seen[batch.node_id] = now
        self._released.discard(batch.node_id)

    def released(self, node_id: str) -> None:
        """A job left the node: its last sample still counts that job's VRAM, so the node's measured use reads 0 in
        gpu_states until it reports again, and only the VRAM committed to jobs counts meanwhile."""
        self._released.add(node_id)

    def refresh(self) -> None:
        """Bring each node's status up to date in the NodeStore: online while it reports within the heartbeat
        timeout, offline once it stops. A rented node is provisioning until its first report and stays stopped
        once stopped."""
        for node in self._all():
            live = self._live(node)
            if (live.status, live.last_seen) != (node.status, node.last_seen):
                self._nodes.upsert(live)

    def views(self) -> list[NodeView]:
        """Every node, declared then rented, with its GPUs' latest measurements."""
        views = []
        for node in self._all():
            latest = self._metrics.latest(node.id)
            samples = {g.index: g for g in latest.gpus} if latest else {}
            gpus = []
            for gpu in node.gpus:
                sample = samples.get(gpu.index)
                gpus.append(
                    GpuView(
                        index=gpu.index,
                        model=gpu.model,
                        vram_total_gb=self._fleet.gpu_models[gpu.model].vram_gb,
                        utilization_pct=sample.utilization_pct if sample else None,
                        memory_used_mb=sample.memory_used_mb if sample else None,
                        temperature_c=sample.temperature_c if sample else None,
                    )
                )
            views.append(NodeView(**self._live(node).model_dump(exclude={"gpus"}), gpus=gpus))
        return views

    def gpu_states(self) -> list[GpuState]:
        """What placement needs: every GPU of every node, its VRAM from the catalog, the VRAM measured in use, its
        node's cost, and whether the node is online. Committed VRAM is left at 0 for the scheduler to count."""
        return [
            GpuState(
                node_id=view.id,
                gpu_index=gpu.index,
                node_kind=view.kind,
                vram_total_gb=gpu.vram_total_gb,
                vram_used_gb=0 if view.id in self._released else (gpu.memory_used_mb or 0) / MB_PER_GB,
                vram_committed_gb=0,
                cost_per_hour=view.cost_per_hour,
                online=view.status == "online",
            )
            for view in self.views()
            for gpu in view.gpus
        ]

    def _all(self) -> list[Node]:
        """Declared nodes in fleet.yaml order, then rented ones by id."""
        stored = {n.id: n for n in self._nodes.list()}
        rented = sorted(
            (n for n in stored.values() if n.kind == "cloud" and n.id not in self._declared), key=lambda n: n.id
        )
        return [stored[i] for i in self._declared if i in stored] + rented

    def _live(self, node: Node) -> Node:
        """The node with its status and last_seen as of now."""
        seen = self._last_seen.get(node.id)
        status: NodeStatus
        if node.status == "stopped":
            status = "stopped"
        elif seen is None:
            status = "provisioning" if node.kind == "cloud" else "offline"
        else:
            status = "online" if self._clock() - seen <= self._timeout else "offline"
        return node.model_copy(update={"status": status, "last_seen": seen})
