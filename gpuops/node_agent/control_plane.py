"""How a node agent talks to the control plane."""

from abc import ABC, abstractmethod

import httpx

from gpuops.api.schemas import JobStatusReport, NodeOrders
from gpuops.domain.telemetry import TelemetryBatch


class ControlPlane(ABC):
    @abstractmethod
    def push_telemetry(self, batch: TelemetryBatch) -> None: ...

    @abstractmethod
    def orders(self, node_id: str) -> NodeOrders: ...

    @abstractmethod
    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> None: ...


class HttpControlPlane(ControlPlane):
    """The node agent routes of the API, with the collector token. Raises httpx.HTTPStatusError on an error."""

    def __init__(self, client: httpx.Client, token: str) -> None:
        self._client = client  # its base_url is the control plane's
        self._headers = {"Authorization": f"Bearer {token}"}

    def push_telemetry(self, batch: TelemetryBatch) -> None:
        raise NotImplementedError

    def orders(self, node_id: str) -> NodeOrders:
        raise NotImplementedError

    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> None:
        raise NotImplementedError
