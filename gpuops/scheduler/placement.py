"""Where a job goes. Deterministic: the agent may suggest, but this decides."""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import MAX_IMPORTANCE, MIN_IMPORTANCE, Job, Placement, SchedulingConfig
from gpuops.scheduler.estimates import remaining_s


class PlacementPolicy(ABC):
    """Decides where one job goes, from the GPUs' state alone. Pure: it changes nothing."""

    @abstractmethod
    def place(
        self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float, now: datetime
    ) -> Placement:
        """Run on specific GPUs of one node, preempt lower jobs that checkpoint to make room, queue (may fit
        later), or reject (can never fit), with the reason. Queued jobs are offered highest importance first."""


class BestFitPlacement(PlacementPolicy):
    """Free VRAM of a GPU = total - reserve - max(measured, committed). Among the GPUs where the job fits, it takes
    the cheapest (local GPUs cost nothing), then the one that leaves the least free VRAM, so big GPUs stay
    available for big jobs. Cloud GPUs are only for jobs that allow cloud."""

    def __init__(self, scheduling: SchedulingConfig) -> None:
        self._scheduling = scheduling

    def place(
        self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float, now: datetime
    ) -> Placement:
        spec = job.spec
        gpus = [
            g
            for g in gpus
            if (spec.allow_cloud or g.node_kind != "cloud")
            and (spec.max_cost_per_hour is None or g.cost_per_hour <= spec.max_cost_per_hour)
        ]
        if not any(
            sum(g.vram_total_gb - vram_reserve_gb >= spec.estimated_vram_gb for g in node) >= spec.gpus
            for node in _by_node(gpus)
        ):
            return Placement(decision="reject", reason="no GPU it may use within its cost cap can ever hold it")

        # Least important first, then biggest, so as few jobs as possible are stopped.
        stoppable = sorted(
            (r for r in running if self._may_stop(r, spec.importance, now)),
            key=lambda r: (r.spec.importance, -r.spec.estimated_vram_gb),
        )
        # On each node, the GPUs needing the fewest stops, then leaving the least free VRAM (best fit).
        # Across nodes: fewest stops, then cheapest, then best fit. Running without stopping anything always wins.
        best: tuple[int, float, float, list[GpuState], list[str]] | None = None
        for node in _by_node(gpus):
            rooms = [r for g in node if (r := self._room(job, g, stoppable, vram_reserve_gb))]
            if len(rooms) < spec.gpus:
                continue
            picked = sorted(rooms, key=lambda r: (len(r[0]), r[1]))[: spec.gpus]
            stops = [v.id for v in stoppable if any(v.id in r[0] for r in picked)]
            cost = sum(r[2].cost_per_hour for r in picked)
            option = (len(stops), cost, sum(r[1] for r in picked), [r[2] for r in picked], stops)
            if best is None or option[:3] < best[:3]:
                best = option

        if best is None:
            return Placement(decision="queue", reason="not enough free VRAM now; it fits once other jobs finish")
        *_, chosen, stops = best
        where = dict(node_id=chosen[0].node_id, gpu_indices=[g.gpu_index for g in chosen])
        if not stops:
            return Placement(decision="run", reason="fits with the least VRAM left over", **where)
        reason = f"stops {', '.join(stops)} at their next checkpoint to make room"
        return Placement(decision="preempt", preempt_job_ids=stops, reason=reason, **where)

    @staticmethod
    def _room(
        job: Job, gpu: GpuState, stoppable: list[Job], reserve: float
    ) -> tuple[list[str], float, GpuState] | None:
        """The jobs to stop on this GPU for the job to fit, and the VRAM then left over; None if it can't."""
        spec = job.spec
        if not gpu.online or (spec.exclusive_gpu and gpu.vram_committed_gb > 0):
            return None
        free = gpu.vram_total_gb - reserve - max(gpu.vram_used_gb, gpu.vram_committed_gb)
        stops: list[str] = []
        for victim in (v for v in stoppable if _runs_on(v, gpu)):
            if free >= spec.estimated_vram_gb:
                break
            stops.append(victim.id)
            free += victim.spec.estimated_vram_gb
        return (stops, free - spec.estimated_vram_gb, gpu) if free >= spec.estimated_vram_gb else None

    def _may_stop(self, victim: Job, importance: int, now: datetime) -> bool:
        """Whether a job of this importance may ask the running victim to stop at its next checkpoint.
        `running` only holds running jobs, so a job already stopping is never asked twice."""
        v = victim.spec.importance
        if not victim.spec.checkpointable or v >= importance:
            return False
        if importance == MAX_IMPORTANCE or v == MIN_IMPORTANCE:
            return True
        s = self._scheduling
        left = remaining_s(victim, now)
        near_end = (victim.progress or 0) >= s.spare_if_progress_at_least or (
            left is not None and left < s.spare_if_remaining_under_minutes * 60
        )
        just_resumed = (
            victim.resume_count > 0
            and victim.started_at is not None
            and now - victim.started_at < timedelta(minutes=s.resume_protection_minutes)
        )
        return not (near_end or just_resumed)


def _by_node(gpus: list[GpuState]) -> list[list[GpuState]]:
    """The GPUs grouped by node, in their order."""
    nodes: dict[str, list[GpuState]] = {}
    for g in gpus:
        nodes.setdefault(g.node_id, []).append(g)
    return list(nodes.values())


def _runs_on(job: Job, gpu: GpuState) -> bool:
    """Whether the job is placed on this GPU."""
    p = job.placement
    return p is not None and p.node_id == gpu.node_id and gpu.gpu_index in p.gpu_indices
