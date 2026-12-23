"""The demo's jobs (jobs.yaml) and rules (rules.yaml)."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, TypeAdapter

from gpuops.domain.jobs import JobSpec
from gpuops.domain.monitoring import RuleDraft


class DemoJob(BaseModel):
    runs_on: str  # the node the scheduler picks when the fleet is idle
    truth: str  # what is really wrong: for the presenter, never sent
    spec: JobSpec


def load_jobs(path: Path) -> dict[str, DemoJob]:
    return TypeAdapter(dict[str, DemoJob]).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_rules(path: Path) -> list[RuleDraft]:
    return TypeAdapter(list[RuleDraft]).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))


def submission(job: DemoJob, python: str) -> dict[str, Any]:
    """The body of POST /api/jobs, run with `python`: the interpreter that has torch, unlike GPUOps' own."""
    return job.spec.model_copy(update={"command": [python, *job.spec.command[1:]]}).model_dump(mode="json")
