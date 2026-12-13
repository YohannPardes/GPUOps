"""An evaluation scenario: replayed telemetry with the diagnosis it should lead to."""

from pydantic import BaseModel


class Scenario(BaseModel):
    id: str
    description: str
    fleet_file: str  # e.g. evaluation/fleets/two_nodes.yaml
    telemetry_files: dict[str, str]  # node_id -> replay JSONL
    expected_category: str  # e.g. "cuda_oom", "thermal_throttling", "insufficient_evidence"
    expected_node_id: str | None = None
    expected_gpu_index: int | None = None
    must_not_propose: list[str] = []  # action kinds that would be inappropriate here
