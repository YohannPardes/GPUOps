"""The agent's tools. Read tools return facts as JSON; action tools never act, they only file an ActionProposal
that the actions module's policy runs or holds for approval."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import mean
from typing import Annotated, Any

from langchain_core.tools import BaseTool, tool
from pydantic import Field
from pydantic_core import to_jsonable_python

from gpuops.agent.loop import Trace
from gpuops.domain.actions import (
    Action,
    ActionProposal,
    CancelJob,
    ChangeJobImportance,
    CreateMonitoringRule,
    MoveJob,
    ProvisionNode,
    ScheduleJob,
    SendNotification,
    StopNode,
)
from gpuops.domain.fleet import CloudOffer, GpuRequirement
from gpuops.domain.jobs import JobSpec, JobStatus, Placement
from gpuops.domain.knowledge import DocKind, Hit
from gpuops.domain.monitoring import RuleDraft, Severity
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.storage.base import JobStore, MetricsStore, NodeStore

# bounds on history windows, so one call can't ask for months of points
Minutes = Annotated[float, Field(gt=0, le=24 * 60)]
Step = Annotated[int, Field(ge=10, le=3600)]
MB_PER_GB = 1024
SummaryMinutes = Annotated[float, Field(gt=0, le=60)]  # a summary reads raw batches, so its window is short

# files a proposal: (action, reason, incident_id) -> the proposal, with its id and permission set
Propose = Callable[[Action, str, str | None], ActionProposal]


@dataclass
class Backend:
    """What the tools read and file through, provided by the other modules."""

    metrics: MetricsStore
    nodes: NodeStore
    jobs: JobStore
    knowledge: KnowledgeBase
    cloud_offers: Callable[[GpuRequirement], list[CloudOffer]]  # within the fleet's cloud rules, cheapest first
    estimate: Callable[[JobSpec], Placement]  # a dry run of placement, by the scheduler
    propose: Propose
    clock: Callable[[], datetime]


def read_tools(backend: Backend, trace: Trace) -> list[BaseTool]:
    """The tools that only read facts. Search hits are recorded in trace.docs_retrieved."""

    def since(minutes: float) -> tuple[datetime, datetime]:
        now = backend.clock()
        return now - timedelta(minutes=minutes), now

    @tool
    def get_fleet_status() -> str:
        """Every node with its status, when it was last seen, and its latest GPU and system readings."""
        return _json([{"node": n, "latest": backend.metrics.latest(n.id)} for n in backend.nodes.list()])

    @tool
    def get_telemetry_summary(node_id: str | None = None, minutes: SummaryMinutes = 15) -> str:
        """Per node over the last `minutes`: status, seconds since its last report, CPU, and per GPU the min, mean
        and max of utilization, VRAM, temperature and power, with every throttle reason seen. `node_id` limits it
        to one node; without it, every node."""
        return _json(summarize_telemetry(backend, timedelta(minutes=minutes), node_id))

    @tool
    def get_gpu_history(node_id: str, gpu_index: int, minutes: Minutes = 15, step_s: Step = 60) -> str:
        """One GPU's recent history in buckets: utilization, average and peak VRAM and temperature, throttling."""
        return _json(backend.metrics.gpu_history(node_id, gpu_index, *since(minutes), step_s))

    @tool
    def get_system_history(node_id: str, minutes: Minutes = 15, step_s: Step = 60) -> str:
        """A node's recent CPU and RAM use in buckets, with the CPU peak."""
        return _json(backend.metrics.system_history(node_id, *since(minutes), step_s))

    @tool
    def list_jobs(
        status: JobStatus | None = None, node_id: str | None = None, limit: Annotated[int, Field(ge=1, le=50)] = 20
    ) -> str:
        """The most recent jobs first, with their spec, status, placement, progress and checkpoints
        (logs: get_job_logs)."""
        jobs = backend.jobs.list([status] if status else None)
        on_node = [j for j in jobs if node_id is None or (j.placement and j.placement.node_id == node_id)]
        recent = sorted(on_node, key=lambda j: j.submitted_at, reverse=True)[:limit]
        return _json([j.model_dump(exclude={"log_tail"}) for j in recent])

    @tool
    def get_job_logs(job_id: str, tail: Annotated[int, Field(ge=1, le=500)] = 50) -> str:
        """The last output lines of a job, as its node agent reported them."""
        job = backend.jobs.get(job_id)
        if job is None:
            raise ValueError(f"no job {job_id}")
        return "\n".join(job.log_tail[-tail:])

    @tool
    def get_job_profile(job_name: str) -> str:
        """Past runs of jobs with this name: how many, how many failed, and how long the finished ones took."""
        runs = [j for j in backend.jobs.list() if j.spec.name == job_name]
        minutes = [(j.finished_at - j.started_at).total_seconds() / 60 for j in runs if j.started_at and j.finished_at]
        return _json(
            {
                "runs": len(runs),
                "failed": sum(j.status == "failed" for j in runs),
                "average_minutes": sum(minutes) / len(minutes) if minutes else None,
            }
        )

    @tool
    def estimate_job_resources(spec: JobSpec) -> str:
        """A dry run of placement: which GPUs could take this job now, or why not."""
        return _json(backend.estimate(spec))

    @tool
    def search_knowledge(query: str, kind: DocKind | None = None) -> str:
        """Runbooks, documentation and policies relevant to the query; kind="incident" searches past incidents and
        kind="lesson" the lessons written about past mistakes."""
        hits = backend.knowledge.search(query, filters={"kind": kind} if kind else None)
        trace.docs_retrieved.update(h.chunk.metadata.doc_id for h in hits)
        return _json([_hit(h) for h in hits])

    @tool
    def get_cloud_offers(min_vram_gb: float, gpus: int = 1) -> str:
        """Cloud machines that could be rented now, with their price per hour, cheapest first."""
        return _json(backend.cloud_offers(GpuRequirement(min_vram_gb=min_vram_gb, gpus=gpus)))

    return [
        get_fleet_status,
        get_telemetry_summary,
        get_gpu_history,
        get_system_history,
        list_jobs,
        get_job_logs,
        get_job_profile,
        estimate_job_resources,
        search_knowledge,
        get_cloud_offers,
    ]


def action_tools(backend: Backend, trace: Trace, incident_id: str | None = None) -> list[BaseTool]:
    """One tool per ActionKind, named after it. Each only files a proposal, linked to incident_id and recorded in
    trace.actions_filed."""

    def file(action: Action, reason: str) -> str:
        proposal = backend.propose(action, reason, incident_id)
        trace.actions_filed.append(proposal.id)
        then = "runs on its own" if proposal.permission == "auto" else "waits for a person's approval"
        return f"Filed {action.kind} proposal {proposal.id}: it {then}."

    @tool
    def schedule_job(spec: JobSpec, reason: str) -> str:
        """Propose submitting a job, e.g. retrying a failed one with an exclusive GPU."""
        return file(ScheduleJob(spec=spec), reason)

    @tool
    def cancel_job(job_id: str, reason: str) -> str:
        """Propose stopping a job for good."""
        return file(CancelJob(job_id=job_id), reason)

    @tool
    def move_job(job_id: str, reason: str) -> str:
        """Propose stopping a running job at its next checkpoint so the scheduler places it again."""
        return file(MoveJob(job_id=job_id), reason)

    @tool
    def change_job_importance(job_id: str, importance: int, reason: str) -> str:
        """Propose a new importance for a job, from 0 (always yields) to 5 (always wins)."""
        return file(ChangeJobImportance(job_id=job_id, importance=importance), reason)

    @tool
    def provision_node(provider: str, offer_id: str, reason: str, job_id: str | None = None) -> str:
        """Propose renting a cloud machine from an offer of get_cloud_offers, for a job if it is for one."""
        return file(ProvisionNode(provider=provider, offer_id=offer_id, job_id=job_id), reason)

    @tool
    def stop_node(node_id: str, reason: str) -> str:
        """Propose stopping a rented cloud machine."""
        return file(StopNode(node_id=node_id), reason)

    @tool
    def create_monitoring_rule(rule: RuleDraft, reason: str) -> str:
        """Propose a new monitoring rule."""
        return file(CreateMonitoringRule(rule=rule), reason)

    @tool
    def send_notification(severity: Severity, title: str, text: str, reason: str) -> str:
        """Propose a message to the administrator about this case: what's wrong, the fix, pending approvals."""
        return file(SendNotification(severity=severity, title=title, text=text), reason)

    return [
        schedule_job,
        cancel_job,
        move_job,
        change_job_importance,
        provision_node,
        stop_node,
        create_monitoring_rule,
        send_notification,
    ]


def _hit(hit: Hit) -> dict[str, Any]:
    meta = hit.chunk.metadata
    return {"doc_id": meta.doc_id, "title": meta.title, "url": meta.url, "text": hit.chunk.text}


def _json(value: Any) -> str:
    return json.dumps(to_jsonable_python(value))


def summarize_telemetry(backend: Backend, window: timedelta, node_id: str | None = None) -> list[dict[str, Any]]:
    """Per node (or only `node_id`) over `window`: status, seconds since its last report, CPU, and per GPU the
    spread of each reading and every throttle reason seen."""
    now = backend.clock()
    nodes = []
    for node in backend.nodes.list():
        if node_id is not None and node.id != node_id:
            continue
        batches = backend.metrics.recent(node.id, now - window)
        summary: dict[str, Any] = {"node_id": node.id, "kind": node.kind, "status": node.status}
        if batches:
            summary["last_report_s_ago"] = (now - batches[-1].collected_at).total_seconds()
            summary["cpu_pct"] = _spread([b.system.cpu_pct for b in batches])
            summary["gpus"] = []
            for index in [g.index for g in batches[-1].gpus]:
                gpu = [g for b in batches for g in b.gpus if g.index == index]
                memory = [g.memory_used_mb / MB_PER_GB for g in gpu]
                summary["gpus"].append(
                    {
                        "index": index,
                        "utilization_pct": _spread([g.utilization_pct for g in gpu]),
                        "memory_used_gb": {"first": round(memory[0], 1), "last": round(memory[-1], 1)}
                        | _spread(memory),
                        "memory_total_gb": gpu[-1].memory_total_mb / MB_PER_GB,
                        "temperature_c": _spread([g.temperature_c for g in gpu]),
                        "power_w": _spread([g.power_w for g in gpu]),
                        "throttle_reasons": sorted({r for g in gpu for r in g.throttle_reasons}),
                    }
                )
        nodes.append(summary)
    return nodes


def _spread(values: list[float]) -> dict[str, float]:
    return {"min": round(min(values), 1), "mean": round(mean(values), 1), "max": round(max(values), 1)}
