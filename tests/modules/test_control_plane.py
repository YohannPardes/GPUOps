"""HttpControlPlane against a stand-in for the API's node agent routes (no network)."""

from datetime import UTC, datetime

import httpx
import pytest

from gpuops.domain.jobs import Assignment, JobStatusReport, NodeOrders
from gpuops.node_agent.control_plane import ControlPlaneUnavailable, HttpControlPlane, JobNotPlaced
from tests.modules.samples import batch

TOKEN = "secret-token"
ORDERS = NodeOrders(start=[Assignment(job_id="j1", command=["x"], gpu_indices=[0])], stop=["j2"])


def make(requests: list[httpx.Request], status: int = 200) -> HttpControlPlane:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401)
        if request.method == "GET":
            return httpx.Response(status, content=ORDERS.model_dump_json())
        return httpx.Response(204 if status == 200 else status)

    client = httpx.Client(base_url="http://control", transport=httpx.MockTransport(handle))
    return HttpControlPlane(client, TOKEN)


def test_telemetry_is_posted_with_the_token() -> None:
    requests: list[httpx.Request] = []
    sample = batch("ws", datetime(2026, 12, 14, tzinfo=UTC))
    make(requests).push_telemetry(sample)
    [request] = requests
    assert (request.method, request.url.path) == ("POST", "/api/telemetry")
    assert request.content.decode() == sample.model_dump_json()


def test_orders_are_read_from_the_nodes_assignments() -> None:
    requests: list[httpx.Request] = []
    assert make(requests).orders("ws") == ORDERS
    assert requests[0].url.path == "/api/nodes/ws/assignments"


def test_a_job_report_is_posted_to_the_jobs_status() -> None:
    requests: list[httpx.Request] = []
    report = JobStatusReport(status="running", progress=0.5)
    make(requests).report("ws", "j1", report)
    [request] = requests
    assert (request.method, request.url.path) == ("POST", "/api/nodes/ws/jobs/j1/status")
    assert JobStatusReport.model_validate_json(request.content) == report


def test_a_report_for_a_job_not_placed_on_the_node_raises_job_not_placed() -> None:
    with pytest.raises(JobNotPlaced):
        make([], status=404).report("ws", "j1", JobStatusReport(status="running"))


def test_a_server_error_or_no_connection_means_unavailable() -> None:
    with pytest.raises(ControlPlaneUnavailable):
        make([], status=500).report("ws", "j1", JobStatusReport(status="running"))
    with pytest.raises(ControlPlaneUnavailable):
        make([], status=503).orders("ws")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    down = HttpControlPlane(httpx.Client(base_url="http://control", transport=httpx.MockTransport(refuse)), TOKEN)
    with pytest.raises(ControlPlaneUnavailable):
        down.push_telemetry(batch("ws", datetime(2026, 12, 14, tzinfo=UTC)))
