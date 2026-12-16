"""The NodeAgent contract: one step pushes telemetry, reports its jobs, then follows the control plane's orders."""

from datetime import UTC, datetime

import pytest

from gpuops.api.schemas import Assignment, NodeOrders
from gpuops.node_agent.agent import NodeAgent
from gpuops_job import CHECKPOINTED_EXIT_CODE
from tests.fakes import FakeControlPlane, FakeExecutor, ListSource
from tests.modules.samples import batch

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


class Rig:
    def __init__(self) -> None:
        self.executor = FakeExecutor()
        self.control = FakeControlPlane()
        self.agent = NodeAgent("ws", ListSource([batch("ws", T0), batch("ws", T0)]), self.executor, self.control)

    def order(self, start: tuple[str, ...] = (), stop: tuple[str, ...] = (), resume: bool = False) -> None:
        self.control.next_orders = NodeOrders(
            start=[Assignment(job_id=j, command=["python", "t.py"], gpu_indices=[0], resume=resume) for j in start],
            stop=list(stop),
        )

    def statuses(self, job_id: str) -> list[str]:
        return [r.status for _, j, r in self.control.reports if j == job_id]


@pytest.fixture
def rig() -> Rig:
    return Rig()


def test_each_step_pushes_a_sample_until_the_source_runs_out(rig: Rig) -> None:
    for _ in range(3):
        rig.agent.step()
    assert [b.node_id for b in rig.control.batches] == ["ws", "ws"]


def test_an_assignment_is_started_once_on_its_gpus_and_reported_running(rig: Rig) -> None:
    rig.order(start=("j1",))
    rig.agent.step()
    rig.agent.step()  # the control plane may still list it until it sees the report

    assert rig.executor.started == [("j1", [0])]
    assert rig.statuses("j1")[0] == "running"
    assert all(node == "ws" for node, _, _ in rig.control.reports)


def test_a_running_job_reports_its_progress_and_last_checkpoint(rig: Rig) -> None:
    rig.order(start=("j1",))
    rig.agent.step()
    rig.executor.checkpoint("j1", 0.4, T0)
    rig.agent.step()

    report = rig.control.reports[-1][2]
    assert (report.status, report.progress, report.checkpoint_at) == ("running", 0.4, T0)


def test_a_finished_job_is_reported_once_with_its_exit_and_logs(rig: Rig) -> None:
    rig.order(start=("ok", "bad", "saved"))
    rig.agent.step()
    rig.order()
    rig.executor.finish("ok", "succeeded")
    rig.executor.finish("bad", "failed")
    rig.executor.finish("saved", "checkpointed")
    rig.agent.step()
    rig.agent.step()

    final = {j: r for _, j, r in rig.control.reports if r.status != "running"}
    assert (final["ok"].status, final["ok"].exit_code) == ("succeeded", 0)
    assert final["bad"].status == "failed"
    assert (final["saved"].status, final["saved"].exit_code) == ("checkpointed", CHECKPOINTED_EXIT_CODE)
    assert final["bad"].log_tail
    assert len([r for _, _, r in rig.control.reports if r.status != "running"]) == 3


def test_a_stop_order_is_passed_to_the_job_once(rig: Rig) -> None:
    rig.order(start=("j1",))
    rig.agent.step()
    rig.order(stop=("j1", "unknown"))
    rig.agent.step()
    rig.agent.step()
    assert rig.executor.stop_requests == ["j1"]


def test_a_resumed_job_can_be_stopped_again(rig: Rig) -> None:
    rig.order(start=("j1",))
    rig.agent.step()
    rig.order(stop=("j1",))
    rig.agent.step()
    rig.executor.finish("j1", "checkpointed")
    rig.order()
    rig.agent.step()
    rig.order(start=("j1",), resume=True)
    rig.agent.step()
    rig.order(stop=("j1",))
    rig.agent.step()

    assert [j for j, _ in rig.executor.started] == ["j1", "j1"]
    assert rig.executor.stop_requests == ["j1", "j1"]
