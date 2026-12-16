"""How a node agent talks to the control plane."""

from abc import ABC, abstractmethod

import httpx

from gpuops.domain.jobs import JobStatusReport, NodeOrders
from gpuops.domain.telemetry import TelemetryBatch


class JobNotPlaced(LookupError):
    """The control plane no longer places this job on this node (it was cancelled or moved)."""


class ControlPlaneUnavailable(ConnectionError):
    """The control plane can't be reached or failed to answer. The caller retries later."""


class ControlPlane(ABC):
    """Every call raises ControlPlaneUnavailable when the control plane can't be reached or fails."""

    @abstractmethod
    def push_telemetry(self, batch: TelemetryBatch) -> None:
        """Send one telemetry sample of this node."""

    @abstractmethod
    def orders(self, node_id: str) -> NodeOrders:
        """What the node must start, stop and kill now."""

    @abstractmethod
    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> None:
        """Raises JobNotPlaced if the control plane doesn't place this job on this node."""


class HttpControlPlane(ControlPlane):
    """The node agent routes of the API, with the collector token. The caller's client sets the timeouts."""

    def __init__(self, client: httpx.Client, token: str) -> None:
        self._client = client  # its base_url is the control plane's
        self._headers = {"Authorization": f"Bearer {token}"}

    def push_telemetry(self, batch: TelemetryBatch) -> None:
        self._post("/api/telemetry", batch.model_dump_json())

    def orders(self, node_id: str) -> NodeOrders:
        try:
            response = self._client.get(f"/api/nodes/{node_id}/assignments", headers=self._headers)
            return NodeOrders.model_validate_json(response.raise_for_status().content)
        except httpx.HTTPError as error:
            raise ControlPlaneUnavailable(str(error)) from error

    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> None:
        try:
            self._post(f"/api/nodes/{node_id}/jobs/{job_id}/status", report.model_dump_json())
        except ControlPlaneUnavailable as error:
            cause = error.__cause__
            if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == httpx.codes.NOT_FOUND:
                raise JobNotPlaced(job_id) from cause
            raise

    def _post(self, path: str, body: str) -> None:
        headers = self._headers | {"Content-Type": "application/json"}
        try:
            self._client.post(path, content=body, headers=headers).raise_for_status()
        except httpx.HTTPError as error:
            raise ControlPlaneUnavailable(str(error)) from error
