"""The node agent: runs on a GPU machine, reports its telemetry and runs the jobs the control plane gives it."""

from contextlib import suppress

from gpuops.domain.jobs import JobStatusReport
from gpuops.node_agent.control_plane import ControlPlane, ControlPlaneUnavailable, JobNotPlaced
from gpuops.node_agent.executors.base import JobExecutor, JobHandle, JobStartFailed
from gpuops.node_agent.sources.base import TelemetrySource, TelemetryUnavailable
from gpuops_job import CHECKPOINTED_EXIT_CODE

LOG_TAIL = 50  # lines sent with each report


class NodeAgent:
    """Runs on one GPU machine. It holds no state the control plane needs: on a restart, the jobs it ran are lost."""

    def __init__(self, node_id: str, source: TelemetrySource, executor: JobExecutor, control: ControlPlane) -> None:
        self._node_id = node_id
        self._source = source
        self._executor = executor
        self._control = control
        self._handles: dict[str, JobHandle] = {}  # the jobs it runs, by id
        self._stop_sent: set[str] = set()
        self._killed: set[str] = set()  # each kill is carried out and reported once

    def step(self) -> None:
        """One poll: push a telemetry sample, report the state of every job it runs (dropping finished ones),
        then start new assignments, pass stop requests on and carry out kills (once each). The main loop calls it
        on a timer.
        A job the control plane no longer places here is killed; a job that can't start is reported failed.
        Raises ControlPlaneUnavailable when jobs can't be reported or orders fetched, so the loop backs off;
        a sample that can't be read or sent is skipped and doesn't stop the jobs' part."""
        with suppress(TelemetryUnavailable, ControlPlaneUnavailable):  # a lost sample doesn't stop the jobs' part
            if batch := self._source.sample():
                self._control.push_telemetry(batch)
        for handle in list(self._handles.values()):
            self._report(handle)
        orders = self._control.orders(self._node_id)
        for assignment in orders.start:
            if assignment.job_id in self._handles:
                continue
            try:
                handle = self._executor.start(assignment)
            except JobStartFailed as error:
                self._send(assignment.job_id, JobStatusReport(status="failed", log_tail=[str(error)]))
                continue
            self._handles[assignment.job_id] = handle
            self._report(handle)
        for job_id in orders.stop:
            if job_id in self._handles and job_id not in self._stop_sent:
                self._executor.request_stop(self._handles[job_id])
                self._stop_sent.add(job_id)
        for job_id in orders.kill:
            if job_id not in self._killed:
                self._kill(job_id)
                self._killed.add(job_id)

    def _kill(self, job_id: str) -> None:
        """Kill the job and report it failed; a job it never started is reported failed too, so the control plane
        hears it is gone."""
        handle = self._handles.get(job_id)
        if handle is None:
            self._send(job_id, JobStatusReport(status="failed"))
            return
        self._executor.kill(handle)
        self._report(handle)  # reports it failed and forgets it

    def _report(self, handle: JobHandle) -> None:
        """Report the job, and forget it once it ended. Its status is read once, so the report sent is the state
        it is forgotten on."""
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
        if not self._send(handle.job_id, report):
            self._executor.kill(handle)
            status = "failed"
        if status != "running":
            del self._handles[handle.job_id]
            self._stop_sent.discard(handle.job_id)

    def _send(self, job_id: str, report: JobStatusReport) -> bool:
        """False if the control plane no longer places the job on this node."""
        try:
            self._control.report(self._node_id, job_id, report)
        except JobNotPlaced:
            return False
        return True
