"""The demo: its simulated machines trigger the rule for the reasons it claims, and its jobs land where it says."""

import sys
from pathlib import Path

import pytest

from demo.catalog import DemoJob, load_jobs, load_rules, submission
from demo.report import report_text
from demo.simulated import EVERY_S, BusyExecutor, SimulatedSource, load_phases
from gpuops.config import load_config
from gpuops.domain.fleet import FleetConfig, GpuState
from gpuops.domain.incidents import Evidence, IncidentReport
from gpuops.domain.jobs import Assignment, SchedulingConfig
from gpuops.domain.monitoring import Anomaly, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.fleet.config import load_fleet
from gpuops.monitoring.rule_engine import RuleEngine
from gpuops.scheduler.placement import BestFitPlacement
from gpuops.scheduler.scheduler import Scheduler
from gpuops.storage.sqlite import SqliteJobStore
from tests.fakes import FakeClock

DEMO = Path(__file__).parents[2] / "demo"
CONFIG = load_config(DEMO / "config.yaml")
FLEET: FleetConfig = load_fleet(CONFIG.fleet_file)
JOBS = load_jobs(DEMO / "jobs.yaml")
SIMULATED = ["lab-1", "lab-2"]
DESKTOP_GB = 8.0  # what the workstation's own programs and a loaded Ollama model may hold


class Machine:
    """A simulated machine that a test samples at the node agent's pace."""

    def __init__(self, node_id: str) -> None:
        self.clock, self.busy, self.batches = FakeClock(), False, list[TelemetryBatch]()
        self.started = self.clock()  # its job, when busy
        node = next(n for n in FLEET.nodes if n.id == node_id)
        phases = load_phases(DEMO / "simulated.yaml")[node_id]
        self.source = SimulatedSource(node, FLEET.gpu_models, phases, lambda: self.busy, self.clock)

    def run_for(self, seconds: int) -> None:
        for _ in range(seconds // EVERY_S):
            self.clock.advance(EVERY_S)
            self.batches.append(self.source.sample())

    def alerts(self, node_id: str) -> list[Anomaly]:
        rules = [
            MonitoringRule(**r.model_dump(), id=r.name, created_by="user") for r in load_rules(DEMO / "rules.yaml")
        ]
        busy = {(node_id, 0): self.started} if self.busy else {}
        engine = RuleEngine(FLEET.defaults.heartbeat_timeout_s)
        return engine.evaluate(rules, {node_id: self.batches}, busy, self.clock())


@pytest.mark.parametrize("node_id", SIMULATED)
def test_a_simulated_machine_idles_without_a_job_and_raises_no_alert(node_id: str) -> None:
    machine = Machine(node_id)
    machine.run_for(120)
    assert all(b.node_id == node_id and b.gpus[0].utilization_pct < 15 for b in machine.batches)
    assert all(b.gpus[0].temperature_c < 50 for b in machine.batches)
    assert machine.alerts(node_id) == []


@pytest.mark.parametrize("node_id", SIMULATED)
def test_a_job_on_it_raises_the_plain_alert_and_the_investigation(node_id: str) -> None:
    machine = Machine(node_id)
    machine.run_for(20)
    machine.busy = True
    machine.run_for(150)
    assert len(machine.alerts(node_id)) == 2


def test_the_two_causes_look_different_in_the_telemetry() -> None:
    readings = {}
    for node_id in SIMULATED:
        machine = Machine(node_id)
        machine.busy = True
        machine.run_for(150)
        readings[node_id] = machine.batches[-1].gpus[0]
    assert readings["lab-1"].throttle_reasons and readings["lab-1"].temperature_c > 85
    assert not readings["lab-2"].throttle_reasons and readings["lab-2"].utilization_pct < 5


def test_the_overheating_card_warms_up_before_it_slows_down() -> None:
    machine = Machine("lab-1")
    machine.busy = True
    machine.run_for(150)
    first, last = machine.batches[0].gpus[0], machine.batches[-1].gpus[0]
    assert first.temperature_c < 60 and first.power_w > 250 and not first.throttle_reasons
    assert last.power_w < 150


def test_the_machine_goes_back_to_idle_when_its_job_ends_and_starts_over_on_the_next() -> None:
    machine = Machine("lab-1")
    machine.busy = True
    machine.run_for(150)
    machine.busy = False
    machine.run_for(300)
    assert machine.batches[-1].gpus[0].utilization_pct < 15 and machine.batches[-1].gpus[0].temperature_c < 50
    machine.busy = True
    machine.run_for(EVERY_S)
    assert not machine.batches[-1].gpus[0].throttle_reasons


def test_the_executor_knows_whether_a_job_runs(tmp_path: Path) -> None:
    executor = BusyExecutor(tmp_path)
    assert not executor.busy()
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    handle = executor.start(Assignment(job_id="j", command=command, gpu_indices=[0]))
    assert executor.busy()
    executor.kill(handle)
    assert not executor.busy()


def _states(used_gb: dict[str, float]) -> list[GpuState]:
    return [
        GpuState(
            node_id=n.id,
            gpu_index=g.index,
            node_kind=n.kind,
            vram_total_gb=FLEET.gpu_models[g.model].vram_gb,
            vram_used_gb=used_gb.get(n.id, 1.0),
            vram_committed_gb=0,
            online=True,
        )
        for n in FLEET.nodes
        for g in n.gpus
    ]


@pytest.mark.parametrize("name", JOBS)
def test_each_job_lands_on_its_machine_whatever_the_order(name: str, tmp_path: Path) -> None:
    job = JOBS[name]
    scheduler = Scheduler(
        SqliteJobStore(tmp_path / "db"), BestFitPlacement(SchedulingConfig()), FakeClock(), lambda: "j"
    )
    placement = scheduler.estimate(job.spec, _states({"workstation": DESKTOP_GB}), FLEET.defaults.vram_reserve_gb)
    assert (placement.decision, placement.node_id) == ("run", job.runs_on)


@pytest.mark.parametrize("name", JOBS)
def test_each_job_has_its_script_and_does_not_tell_what_is_wrong(name: str) -> None:
    job = JOBS[name]
    assert (DEMO / "jobs" / f"{job.spec.command[-1].rsplit('.', 1)[-1]}.py").exists()
    assert job.truth not in str(submission(job, "python"))


def test_a_job_is_submitted_with_the_python_that_has_torch() -> None:
    body = submission(JOBS["job-1"], "C:/envs/torch/python.exe")
    assert body["command"][0] == "C:/envs/torch/python.exe" and body["command"][1:] == JOBS["job-1"].spec.command[1:]


def test_the_report_shows_the_cause_with_its_sources_and_says_which_machines_are_simulated() -> None:
    def incident(node_id: str) -> IncidentReport:
        return IncidentReport(
            incident_id=f"INC-{node_id}",
            node_id=node_id,
            category="other",
            severity="warning",
            symptoms=["low power"],
            hypotheses=[],
            probable_root_cause=f"cause on {node_id}",
            evidence=[Evidence(source="get_job_logs", observation="attempt 12 failed")],
            knowledge_sources=["rb-thermal"],
            confidence="high",
            insufficient_evidence=False,
        )

    text = report_text([incident("workstation"), incident("lab-1")], [], FLEET)
    real, simulated = text.split("\n\n")
    assert "cause on workstation" in real and "[get_job_logs] attempt 12 failed" in real
    assert "simulated" not in real and "simulated" in simulated


def test_the_demo_keeps_its_data_apart_from_the_real_control_plane() -> None:
    real = load_config(DEMO.parent / "config.yaml")
    assert CONFIG.database.resolve() != real.database.resolve()
    assert CONFIG.knowledge.collection != real.knowledge.collection


def test_the_demo_api_only_answers_this_machine() -> None:
    assert CONFIG.server.host == "127.0.0.1"  # it has no login, and the audience is on the same network


def test_every_job_says_what_is_really_wrong() -> None:
    assert all(isinstance(j, DemoJob) and j.truth for j in JOBS.values())
