"""A small backend for the agent's module tests: one node, one failed job, one runbook, one cloud offer."""

from datetime import UTC, datetime
from typing import Any

from gpuops.agent.tools import Backend
from gpuops.domain.actions import ActionKind, ActionProposal
from gpuops.domain.fleet import CloudOffer, Gpu, Node
from gpuops.domain.jobs import Job, JobSpec, Placement
from gpuops.domain.knowledge import DocMetadata
from gpuops.domain.telemetry import GpuPoint, SystemPoint
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import CannedCloud, CannedMetrics, FakeClock, HashEmbedder, InMemoryJobStore, InMemoryNodeStore
from tests.modules.samples import batch

NOW = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
SPEC = JobSpec(name="training", command=["python", "train.py"], estimated_vram_gb=18)
FAILED = Job(
    id="j-1",
    spec=SPEC,
    status="failed",
    submitted_at=NOW,
    placement=Placement(decision="run", node_id="workstation", gpu_indices=[0], reason="fits"),
    exit_code=1,
    log_tail=["torch.OutOfMemoryError: CUDA out of memory"],
)
BATCH = batch("workstation", NOW, util=23.0, cpu=97.0)
GPU_POINT = GpuPoint(
    ts=NOW,
    utilization_pct=23,
    memory_used_mb=24_000,
    memory_used_max_mb=25_000,
    temperature_c=71,
    temperature_max_c=74,
    power_w=300,
    throttled=True,
)
SYSTEM_POINT = SystemPoint(ts=NOW, cpu_pct=97, cpu_max_pct=99, ram_used_mb=20_000)
OFFER = CloudOffer(provider="simulated", offer_id="offer-a100", model="a100-80gb", gpus=1, cost_per_hour=1.6)
RUNBOOK = b"Dataloader bottleneck\n\nGPU underutilized while CPU saturated: raise num_workers."


class RecordingProposals:
    def __init__(self) -> None:
        self.filed: list[ActionProposal] = []

    def __call__(
        self, kind: ActionKind, params: dict[str, Any], reason: str, incident_id: str | None
    ) -> ActionProposal:
        proposal = ActionProposal(
            id=f"a-{len(self.filed) + 1}",
            kind=kind,
            params=params,
            reason=reason,
            incident_id=incident_id,
            permission="approval",
            status="pending",
            idempotency_key=f"{kind}-{len(self.filed)}",
            created_at=NOW,
        )
        self.filed.append(proposal)
        return proposal


def make_backend(proposals: RecordingProposals, clock: FakeClock | None = None) -> Backend:
    knowledge = KnowledgeBase(TextConverter(), Chunker(max_length=300), HashEmbedder(), InMemoryVectorStore(), top_k=3)
    knowledge.ingest(
        RUNBOOK, "text/plain", DocMetadata(doc_id="rb-dataloader", kind="runbook", source="internal", title="t")
    )
    return Backend(
        metrics=CannedMetrics(BATCH, [GPU_POINT], [SYSTEM_POINT]),
        nodes=InMemoryNodeStore(Node(id="workstation", kind="local", status="online", gpus=[Gpu(index=0, model="m")])),
        jobs=InMemoryJobStore(FAILED),
        knowledge=knowledge,
        cloud={"simulated": CannedCloud("simulated", [OFFER])},
        estimate=lambda spec: Placement(decision="queue", reason="5.9 GB free, 18 GB needed"),
        propose=proposals,
        clock=clock or FakeClock(NOW),
    )
