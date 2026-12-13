"""End-to-end harness: the whole control plane through its HTTP API, with fakes only at the edges
(LLM, Telegram, cloud provider, clock). Node agents are played by the test, which pushes telemetry
and reports job results the way a real node agent would."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from gpuops.container import AgentLimits, Dependencies, System, build_system
from gpuops.domain.fleet import FleetConfig
from gpuops.domain.knowledge import Chunk, DocMetadata
from gpuops.fleet.cloud.simulated import SimulatedProvider
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import FakeClock, HashEmbedder, RecordingNotifier, ScriptedLlm

TOKEN = "e2e-collector-token-0123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
MB_PER_GB = 1024

FLEET = {
    "gpu_models": {
        "rtx-5090": {"name": "NVIDIA GeForce RTX 5090", "vram_gb": 32, "power_limit_w": 575},
        "a100-80gb": {"name": "NVIDIA A100 80GB", "vram_gb": 80, "power_limit_w": 400},
    },
    "defaults": {"vram_reserve_gb": 2, "heartbeat_timeout_s": 15},
    "nodes": [{"id": "workstation", "kind": "local", "source": "nvml", "gpus": [{"index": 0, "model": "rtx-5090"}]}],
    "cloud": {
        "max_nodes": 1,
        "max_cost_per_hour": 3.0,
        "idle_stop_minutes": 15,
        "providers": {"simulated": {"offers": [{"model": "a100-80gb", "gpus": 1, "cost_per_hour": 1.6}]}},
    },
}

OOM_RUNBOOK = Chunk(
    id="runbook-cuda-oom#0",
    text="CUDA out of memory: check concurrent workloads on the GPU, reduce batch size or reschedule exclusively.",
    metadata=DocMetadata(doc_id="runbook-cuda-oom", kind="runbook", source="internal", title="CUDA OOM runbook"),
)


MakeE2E = Callable[[list[AIMessage]], "E2E"]


@dataclass
class E2E:
    """What a test drives: the API client, the system's tick, and the fakes it can inspect."""

    client: TestClient
    system: System
    clock: FakeClock
    notifier: RecordingNotifier
    llm: ScriptedLlm

    def tick(self) -> None:
        self.system.tick()

    def push(self, node_id: str = "workstation", **overrides: Any) -> None:
        """One telemetry tick from a node, as its node agent would send it. Healthy values unless overridden."""
        response = self.client.post("/api/telemetry", json=telemetry(node_id, self.clock(), **overrides), headers=AUTH)
        assert response.status_code == 204, response.text

    def push_for(self, seconds: int, every_s: int = 2, node_id: str = "workstation", **overrides: Any) -> None:
        """Telemetry every few seconds for a while, advancing the clock."""
        for _ in range(seconds // every_s):
            self.push(node_id, **overrides)
            self.clock.advance(every_s)

    def submit(self, **spec: Any) -> dict[str, Any]:
        body = {"name": "job", "command": ["python", "train.py"], **spec}
        response = self.client.post("/api/jobs", json=body)
        assert response.status_code == 201, response.text
        return dict(response.json())

    def job(self, job_id: str) -> dict[str, Any]:
        return dict(self.client.get(f"/api/jobs/{job_id}").json())

    def report_job(
        self, node_id: str, job_id: str, status: str, exit_code: int | None = None, logs: tuple[str, ...] = ()
    ) -> None:
        body = {"status": status, "exit_code": exit_code, "log_tail": list(logs)}
        response = self.client.post(f"/api/nodes/{node_id}/jobs/{job_id}/status", json=body, headers=AUTH)
        assert response.status_code == 204, response.text

    def node(self, node_id: str) -> dict[str, Any] | None:
        return next((n for n in self.client.get("/api/fleet").json() if n["id"] == node_id), None)

    def actions(self, status: str | None = None) -> list[dict[str, Any]]:
        return list(self.client.get("/api/actions", params={"status": status} if status else {}).json())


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
        "processes": o.get("processes", []),
    }


@pytest.fixture
def make_e2e(tmp_path: Path) -> "MakeE2E":
    """Builds the system around a scripted LLM. A test passes the LLM answers it expects to be asked for."""

    def make(script: list[AIMessage]) -> E2E:
        # implementations that are not written yet are imported here, so each test fails on its own

        fleet = FleetConfig.model_validate(FLEET)
        clock, notifier, llm, embedder = FakeClock(), RecordingNotifier(), ScriptedLlm(script), HashEmbedder()
        store = InMemoryVectorStore()
        store.upsert([OOM_RUNBOOK], embedder.embed([OOM_RUNBOOK.text]))
        deps = Dependencies(
            llm=llm,
            notifier=notifier,
            embedder=embedder,
            vector_store=store,
            clock=clock,
            cloud_providers={"simulated": SimulatedProvider(fleet.cloud.providers["simulated"].offers, clock)},
        )
        system = build_system(fleet, tmp_path / "gpuops.db", TOKEN, deps, AgentLimits(max_tool_calls=4))
        return E2E(TestClient(system.api), system, clock, notifier, llm)

    return make
