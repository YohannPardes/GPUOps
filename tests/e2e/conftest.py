"""End-to-end contract tests: the whole control plane through its HTTP API, with fakes only at the edges
(LLM, Telegram, cloud provider, clock). The test plays the node agents, pushing telemetry and reporting jobs
the way a real one would.

Tests depend only on the API contract (routes, status codes, the models in gpuops/api/schemas.py and
gpuops/domain/) and on fleet.yaml, never on how the system is built inside: not on tool names, prompts,
the order of work within a cycle, or how many cycles something takes."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from gpuops.api.schemas import JobView
from gpuops.container import Dependencies, System, build_system
from gpuops.domain.actions import ActionProposal
from gpuops.domain.agent import AgentLimits, Budget
from gpuops.domain.decisions import Answerer
from gpuops.domain.fleet import FleetConfig, NodeView
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import NodeOrders, SchedulingConfig
from gpuops.fleet.cloud.simulated import SimulatedProvider
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import FakeClock, FakeLlm, HashEmbedder, RecordingNotifier, UnavailableDecisions

TOKEN = "e2e-collector-token-0123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
FLEET = FleetConfig.model_validate(yaml.safe_load((Path(__file__).parent / "fleet.yaml").read_text()))
BUDGET = Budget(max_tool_calls=4, timeout_s=30, max_tokens=50_000)
LIMITS = AgentLimits(
    incident={"info": BUDGET, "warning": BUDGET, "critical": BUDGET},
    question=BUDGET,
    drafting=BUDGET,
    daily_tokens=1_000_000,
)
SCHEDULING = SchedulingConfig(
    spare_if_progress_at_least=0.8, spare_if_remaining_under_minutes=60, resume_protection_minutes=10
)
MB_PER_GB = 1024
SETTLE_CYCLES = 3  # enough for any chain of work (approve -> run action -> place) to finish

MakeE2E = Callable[..., "E2E"]


@dataclass
class E2E:
    """What a test drives: the API client, the system's cycles, and the fakes it can inspect."""

    client: TestClient
    system: System
    clock: FakeClock
    notifier: RecordingNotifier
    llm: FakeLlm

    def settle(self) -> None:
        """Let the background loop run a few cycles without time passing."""
        for _ in range(SETTLE_CYCLES):
            self.system.tick()

    def push(self, node_id: str = "workstation", **overrides: Any) -> None:
        """One telemetry sample from a node, as its node agent would send it. Healthy values unless overridden."""
        response = self.client.post("/api/telemetry", json=telemetry(node_id, self.clock(), **overrides), headers=AUTH)
        assert response.status_code == 204, response.text

    def push_for(self, seconds: int, every_s: int = 2, node_id: str = "workstation", **overrides: Any) -> None:
        """Telemetry every few seconds for a while, advancing the clock."""
        for _ in range(seconds // every_s):
            self.push(node_id, **overrides)
            self.clock.advance(every_s)

    def wait(self, minutes: float) -> None:
        """Time passes; the node agents that report keep reporting, so none of them goes silent."""
        reporting = [node.id for node in self.fleet() if node.status == "online"]  # before the time passes
        self.clock.advance(minutes * 60)
        for node_id in reporting:
            self.push(node_id)

    def submit(self, **spec: Any) -> JobView:
        body = {"name": "job", "command": ["python", "train.py"], **spec}
        response = self.client.post("/api/jobs", json=body)
        assert response.status_code == 201, response.text
        return JobView.model_validate(response.json())

    def job(self, job_id: str) -> JobView:
        return JobView.model_validate(self.client.get(f"/api/jobs/{job_id}").json())

    def orders(self, node_id: str = "workstation") -> NodeOrders:
        """What the node agent would read on its next poll."""
        response = self.client.get(f"/api/nodes/{node_id}/assignments", headers=AUTH)
        return NodeOrders.model_validate(response.json())

    def start(self, job_id: str, node_id: str = "workstation") -> None:
        """The node agent picks up an assignment and reports the job running."""
        assert job_id in [a.job_id for a in self.orders(node_id).start]
        self.report_job(node_id, job_id, "running")

    def report_job(
        self,
        node_id: str,
        job_id: str,
        status: str,
        exit_code: int | None = None,
        logs: tuple[str, ...] = (),
        progress: float | None = None,
        checkpointed: bool = False,
    ) -> None:
        body = {"status": status, "exit_code": exit_code, "log_tail": list(logs), "progress": progress}
        if checkpointed:
            body["checkpoint_at"] = self.clock().isoformat()
        response = self.client.post(f"/api/nodes/{node_id}/jobs/{job_id}/status", json=body, headers=AUTH)
        assert response.status_code == 204, response.text

    def fleet(self) -> list[NodeView]:
        return [NodeView.model_validate(n) for n in self.client.get("/api/fleet").json()]

    def node(self, node_id: str) -> NodeView | None:
        return next((n for n in self.fleet() if n.id == node_id), None)

    def incidents(self) -> list[IncidentReport]:
        return [IncidentReport.model_validate(i) for i in self.client.get("/api/incidents").json()]

    def actions(self, status: str | None = None) -> list[ActionProposal]:
        response = self.client.get("/api/actions", params={"status": status} if status else {})
        return [ActionProposal.model_validate(a) for a in response.json()]


def telemetry(node_id: str, at: datetime, **o: Any) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "collected_at": at.isoformat(),
        "gpus": [
            {
                "index": o.get("gpu_index", 0),
                "uuid": f"GPU-{node_id}-{o.get('gpu_index', 0)}",
                "utilization_pct": o.get("util", 85.0),
                "memory_util_pct": 50.0,
                "memory_used_mb": o.get("vram_used_gb", 20.0) * MB_PER_GB,
                "memory_total_mb": o.get("vram_total_gb", 32.0) * MB_PER_GB,
                "temperature_c": o.get("temp", 62.0),
                "power_w": 420.0,
                "throttle_reasons": o.get("throttle", []),
            }
        ],
        "system": {"cpu_pct": o.get("cpu", 35.0), "ram_used_mb": 20000.0, "ram_total_mb": 65536.0},
        "processes": [],
    }


@pytest.fixture
def make_e2e(tmp_path: Path) -> MakeE2E:
    """Builds the system around a FakeLlm; keyword arguments go to FakeLlm. `answerers` replace the decision
    answerers, which are otherwise all down."""

    def make(answerers: dict[Answerer, Any] | None = None, **llm: Any) -> E2E:
        clock, notifier, fake_llm = FakeClock(), RecordingNotifier(), FakeLlm(**llm)
        deps = Dependencies(
            llm=fake_llm,
            notifier=notifier,
            embedder=HashEmbedder(),
            vector_store=InMemoryVectorStore(),
            clock=clock,
            # every answerer is down, so each decision ends on its hard-coded answer or the caller's safe default
            answerers=answerers or {name: UnavailableDecisions() for name in ("jev", "llm", "ollama")},
            cloud_providers={
                "simulated": SimulatedProvider(FLEET.cloud.providers["simulated"].offers, FLEET.gpu_models)
            },
        )
        system = build_system(FLEET, tmp_path / "gpuops.db", TOKEN, deps, LIMITS, SCHEDULING)
        return E2E(TestClient(system.api), system, clock, notifier, fake_llm)

    return make
