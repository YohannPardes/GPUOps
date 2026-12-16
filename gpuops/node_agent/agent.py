"""The node agent: runs on a GPU machine, reports its telemetry and runs the jobs the control plane gives it."""

from gpuops.node_agent.control_plane import ControlPlane
from gpuops.node_agent.executors.base import JobExecutor
from gpuops.node_agent.sources.base import TelemetrySource


class NodeAgent:
    def __init__(self, node_id: str, source: TelemetrySource, executor: JobExecutor, control: ControlPlane) -> None:
        self._node_id = node_id
        self._source = source
        self._executor = executor
        self._control = control

    def step(self) -> None:
        """One poll: push a telemetry sample, report the state of every job it runs (dropping finished ones),
        then start new assignments and pass stop requests on (once each). The main loop calls it on a timer."""
        raise NotImplementedError
