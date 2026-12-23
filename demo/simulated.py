"""The demo's simulated machines: telemetry made up from simulated.yaml, reacting to whether a job runs there."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, TypeAdapter

from evaluation.generator import generate
from evaluation.scenario import GpuLoad, NodeLoad
from gpuops.domain.fleet import GpuModel, NodeConfig
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.executors.subprocess import SubprocessExecutor
from gpuops.node_agent.sources.base import TelemetrySource

WARM_UP = 0.08  # share of the way to its target temperature a GPU moves between two samples
EVERY_S = 2  # the node agent's pace


class Phase(BaseModel):
    """What the machine's readings show from `after_s` seconds into a job."""

    after_s: float = Field(ge=0)
    load: NodeLoad


class BusyExecutor(SubprocessExecutor):
    """Runs jobs as usual, and tells whether one is running."""

    def busy(self) -> bool:
        return any(process.poll() is None for process in self._processes.values())


class SimulatedSource(TelemetrySource):
    """Idle readings until a job runs, then the phases in order. Temperatures move gradually; the rest jumps."""

    def __init__(
        self,
        node: NodeConfig,
        catalog: dict[str, GpuModel],
        phases: list[Phase],
        busy: Callable[[], bool],
        clock: Callable[[], datetime],
    ) -> None:
        self._node, self._catalog, self._phases = node, catalog, phases
        self._busy, self._clock = busy, clock
        self._job_started: datetime | None = None
        self._temperatures = {g.index: GpuLoad(index=g.index).temperature_c for g in node.gpus}
        self._samples = 0  # seeds the noise, so it differs from one sample to the next

    def sample(self) -> TelemetryBatch:
        now = self._clock()
        self._job_started = (self._job_started or now) if self._busy() else None
        load = self._warming(self._target(now))
        self._samples += 1
        return generate(load, self._node, self._catalog, now, EVERY_S, EVERY_S, seed=self._samples)[0]

    def _target(self, now: datetime) -> NodeLoad:
        if self._job_started is None:
            return NodeLoad(node_id=self._node.id)
        elapsed = (now - self._job_started).total_seconds()
        return [p.load for p in self._phases if p.after_s <= elapsed][-1]

    def _warming(self, target: NodeLoad) -> NodeLoad:
        """The target load, with each GPU's temperature only part of the way there."""
        targets = {g.index: g for g in target.gpus}
        gpus = []
        for index, temperature in self._temperatures.items():
            gpu = targets.get(index, GpuLoad(index=index))
            self._temperatures[index] = temperature + WARM_UP * (gpu.temperature_c - temperature)
            gpus.append(gpu.model_copy(update={"temperature_c": self._temperatures[index]}))
        return target.model_copy(update={"gpus": gpus})

    def close(self) -> None:
        """Holds nothing."""


def load_phases(path: Path) -> dict[str, list[Phase]]:
    """The phases of each simulated machine, by node id. The first phase of each starts at 0."""
    return TypeAdapter(dict[str, list[Phase]]).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
