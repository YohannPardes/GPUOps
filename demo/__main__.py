"""The live demo's commands. The setup and the scenes are in demo/README.md.

uv run python -m demo machines        # the simulated machines' node agents, until Ctrl+C
uv run python -m demo run job-1       # submit jobs of jobs.yaml, by name
uv run python -m demo report          # the agent's reports, newest last
uv run python -m demo reset           # with the control plane stopped: empty the demo's database and collection
"""

import argparse
import os
import sys
import threading
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx
from pydantic import TypeAdapter
from qdrant_client import QdrantClient

from demo.catalog import load_jobs, load_rules, submission
from demo.report import report_text
from demo.simulated import EVERY_S, BusyExecutor, SimulatedSource, load_phases
from gpuops.config import load_config
from gpuops.domain.actions import ActionProposal
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.monitoring import MonitoringRule
from gpuops.fleet.config import load_fleet
from gpuops.loops import Loop, run, run_every
from gpuops.node_agent.agent import NodeAgent
from gpuops.node_agent.control_plane import HttpControlPlane
from gpuops.storage.sqlite import SqliteRuleStore

DEMO = Path(__file__).parent
CONFIG = load_config(DEMO / "config.yaml")
URL = f"http://127.0.0.1:{CONFIG.server.port}"
TIMEOUT_S = 10


def machines() -> None:
    """A node agent per simulated machine, all in this process."""
    fleet, token = load_fleet(CONFIG.fleet_file), os.environ["GPUOPS_COLLECTOR_TOKEN"]
    loops: list[Loop] = []
    for node_id, phases in load_phases(DEMO / "simulated.yaml").items():
        node = next(n for n in fleet.nodes if n.id == node_id)
        executor = BusyExecutor(CONFIG.database.parent / "demo-jobs")
        source = SimulatedSource(node, fleet.gpu_models, phases, executor.busy, partial(datetime.now, UTC))
        control = HttpControlPlane(httpx.Client(base_url=URL, timeout=TIMEOUT_S), token)
        loops.append(partial(run_every, NodeAgent(node_id, source, executor, control).step, EVERY_S))
    print(f"simulated machines reporting to {URL}, Ctrl+C to stop")
    try:
        run(_wait_for_ctrl_c, loops)
    except KeyboardInterrupt:
        pass


def _wait_for_ctrl_c() -> None:
    while True:  # short waits: on Windows, Ctrl+C can't interrupt an endless one
        threading.Event().wait(1)


def submit(names: list[str]) -> None:
    """Submit jobs with DEMO_PYTHON, the interpreter that has torch."""
    jobs = load_jobs(DEMO / "jobs.yaml")
    if unknown := set(names) - jobs.keys():
        sys.exit(f"no job {', '.join(sorted(unknown))}; there are: {', '.join(jobs)}")
    for name in names:
        body = submission(jobs[name], os.environ.get("DEMO_PYTHON", sys.executable))
        response = httpx.post(f"{URL}/api/jobs", json=body, timeout=TIMEOUT_S).raise_for_status()
        print(f"{name} submitted: {response.json()['id']}")


def report() -> None:
    incidents = httpx.get(f"{URL}/api/incidents", timeout=TIMEOUT_S).raise_for_status().json()
    actions = httpx.get(f"{URL}/api/actions", timeout=TIMEOUT_S).raise_for_status().json()
    newest_last = TypeAdapter(list[IncidentReport]).validate_python(incidents)[::-1]
    proposals = TypeAdapter(list[ActionProposal]).validate_python(actions)
    print(report_text(newest_last, proposals, load_fleet(CONFIG.fleet_file)) or "no incident yet")


def reset() -> None:
    """Forget every rehearsal: a past incident would be skipped as a repeat, or found by the agent as an answer.
    The rules of rules.yaml are saved into the new database."""
    CONFIG.database.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        Path(f"{CONFIG.database}{suffix}").unlink(missing_ok=True)
    QdrantClient(url=CONFIG.knowledge.qdrant_url).delete_collection(CONFIG.knowledge.collection)
    store = SqliteRuleStore(CONFIG.database)
    for number, draft in enumerate(load_rules(DEMO / "rules.yaml"), start=1):
        store.save(MonitoringRule(**draft.model_dump(), id=f"demo-{number}", created_by="user"))
    print(f"emptied {CONFIG.database} and collection {CONFIG.knowledge.collection}; now ingest the documents again")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="demo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("machines")
    commands.add_parser("run").add_argument("jobs", nargs="+")
    commands.add_parser("report")
    commands.add_parser("reset")
    args = parser.parse_args()
    match args.command:
        case "machines":
            machines()
        case "run":
            submit(args.jobs)
        case "report":
            report()
        case "reset":
            reset()


if __name__ == "__main__":
    main()
