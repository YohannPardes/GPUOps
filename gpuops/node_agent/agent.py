"""The node agent: runs on a GPU machine, reports its telemetry and runs the jobs the control plane gives it."""

from datetime import UTC, datetime

from gpuops.api.schemas import Assignment, JobStatusReport
from gpuops.domain.jobs import Job, JobHandle, JobSpec
from gpuops.node_agent.control_plane import ControlPlane
from gpuops.node_agent.executors.base import JobExecutor
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops_job import CHECKPOINTED_EXIT_CODE

LOG_TAIL = 50  # lines sent with each report


class NodeAgent:
    def __init__(self, node_id: str, source: TelemetrySource, executor: JobExecutor, control: ControlPlane) -> None:
        self._node_id = node_id
        self._source = source
        self._executor = executor
        self._control = control
        self._handles: dict[str, JobHandle] = {}  # the jobs it runs, by id
        self._stop_sent: set[str] = set()

    def step(self) -> None:
        """One poll: push a telemetry sample, report the state of every job it runs (dropping finished ones),
        then start new assignments and pass stop requests on (once each). The main loop calls it on a timer."""
        batch = self._source.sample()
        if batch:
            self._control.push_telemetry(batch)
        for job_id, handle in list(self._handles.items()):
            self._report(handle)
            if self._executor.status(handle) != "running":
                del self._handles[job_id]
                self._stop_sent.discard(job_id)
        orders = self._control.orders(self._node_id)
        for assignment in orders.start:
            if assignment.job_id not in self._handles:
                self._handles[assignment.job_id] = handle = self._executor.start(
                    _job(assignment), assignment.gpu_indices
                )
                self._report(handle)
        for job_id in orders.stop:
            if job_id in self._handles and job_id not in self._stop_sent:
                self._executor.request_stop(self._handles[job_id])
                self._stop_sent.add(job_id)

    def _report(self, handle: JobHandle) -> None:
        status = self._executor.status(handle)
        state = self._executor.progress(handle)
        exit_code = {"succeeded": 0, "checkpointed": CHECKPOINTED_EXIT_CODE}.get(status)
        report = JobStatusReport(
            status=status,
            exit_code=exit_code,
            log_tail=self._executor.logs(handle, tail=LOG_TAIL),
            progress=state.progress,
            checkpoint_at=state.checkpoint_at,
        )
        self._control.report(self._node_id, handle.job_id, report)


def _job(assignment: Assignment) -> Job:
    """The executor only reads a job's id and command; the rest is filled with placeholders."""
    spec = JobSpec(name=assignment.job_id, command=assignment.command, estimated_vram_gb=1)
    return Job(id=assignment.job_id, spec=spec, status="assigned", submitted_at=datetime.now(UTC))
