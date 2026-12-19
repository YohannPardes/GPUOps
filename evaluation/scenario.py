"""An evaluation scenario: what the fleet's GPUs do, what alerts a person, and the diagnosis it should lead to."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from gpuops.domain.actions import ActionKind
from gpuops.domain.monitoring import Severity

# The labels a diagnosis is scored on. Free-text categories are mapped onto them by scoring.normalize.
Category = Literal[
    "cuda_oom",
    "memory_leak",
    "thermal_throttling",
    "power_throttling",
    "cpu_bottleneck",
    "node_offline",
    "application_error",
    "insufficient_evidence",
]


class GpuLoad(BaseModel):
    """What one GPU does during the scenario. Power is a share of the model's limit, so no GPU numbers live here."""

    index: int = Field(ge=0)
    utilization_pct: float = Field(default=5, ge=0, le=100)
    memory_used_gb: float = Field(default=1, ge=0)
    memory_growth_gb_per_min: float = 0  # a leak
    temperature_c: float = 40
    power_pct: float = Field(default=15, ge=0, le=100)
    throttle_reasons: list[str] = []


class NodeLoad(BaseModel):
    """A node that doesn't idle. GPUs it doesn't list idle; nodes no scenario lists idle too."""

    node_id: str
    gpus: list[GpuLoad] = []
    cpu_pct: float = Field(default=10, ge=0, le=100)
    silent_after_s: float | None = None  # the node stops reporting this long into the scenario


class Alert(BaseModel):
    """What starts the investigation when no job failed: a rule that fired, or a person's report."""

    node_id: str
    gpu_index: int | None = None
    severity: Severity = "warning"
    rule_id: str = "operator-report"
    message: str


class FailedJob(BaseModel):
    """A job that failed at the end of the scenario, with what its node agent reported."""

    name: str
    node_id: str
    gpu_index: int = 0
    estimated_vram_gb: float = Field(gt=0)
    exit_code: int = 1
    log_tail: list[str]


class Scenario(BaseModel):
    id: str
    description: str
    loads: list[NodeLoad] = []
    alert: Alert | None = None
    failed_job: FailedJob | None = None
    # How bad the incident is for the person, from an everyday nuisance or a false alarm (info) to an outage (critical).
    severity: Severity = "warning"
    expected_category: Category
    expected_node_id: str | None = None
    expected_gpu_index: int | None = None  # None: the GPU isn't scored
    must_not_propose: list[ActionKind] = []  # action kinds that would be wrong here

    @model_validator(mode="after")
    def _one_trigger(self) -> "Scenario":
        if (self.alert is None) == (self.failed_job is None):
            raise ValueError(f"scenario {self.id}: give exactly one of alert and failed_job")
        return self


def load_scenarios(path: Path) -> list[Scenario]:
    """The scenarios of a YAML file with a top-level `scenarios` list. ValueError on duplicate ids."""
    scenarios = [Scenario.model_validate(s) for s in yaml.safe_load(path.read_text(encoding="utf-8"))["scenarios"]]
    ids = [s.id for s in scenarios]
    if twice := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"duplicate scenario ids: {twice}")
    return scenarios


SETS = {"dev": "scenarios.yaml", "test": "scenarios-test.yaml"}  # dev: iterated on; test: held out, never tuned on


def load_sets(root: Path, names: list[str]) -> dict[str, list[Scenario]]:
    """The named scenario sets (keys of SETS) under `root`, in the order given. ValueError when an id appears in
    two sets."""
    sets = {name: load_scenarios(root / SETS[name]) for name in names}
    ids = [s.id for scenarios in sets.values() for s in scenarios]
    if twice := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"scenario ids in more than one set: {twice}")
    return sets
