"""The node agent's entry point, on each GPU machine: sample telemetry, run the jobs placed here, report back.

uv sync --group node
GPUOPS_COLLECTOR_TOKEN=... uv run python -m gpuops.node_agent.main --node workstation --control-plane http://server:8000
"""

import argparse
import logging
import os
import threading
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx

from gpuops.container import telemetry_source
from gpuops.fleet.config import load_fleet
from gpuops.loops import run_every
from gpuops.node_agent.agent import NodeAgent
from gpuops.node_agent.control_plane import HttpControlPlane
from gpuops.node_agent.executors.subprocess import SubprocessExecutor

TIMEOUT_S = 10  # per request to the control plane; a step that fails is retried on the next one


def main(argv: list[str] | None = None) -> None:
    """Build the agent for one node of fleet.yaml and step it until Ctrl+C."""
    parser = argparse.ArgumentParser(prog="gpuops-node", description=__doc__.splitlines()[0])
    parser.add_argument("--node", required=True, help="the node's id in fleet.yaml")
    parser.add_argument("--control-plane", required=True, help="the control plane's URL, e.g. http://server:8000")
    parser.add_argument("--fleet", type=Path, default=Path("fleet.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("var/jobs"), help="each job's logs and checkpoints")
    parser.add_argument("--interval", type=float, default=2, help="seconds between steps")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # not a line per request

    node = next((n for n in load_fleet(args.fleet).nodes if n.id == args.node), None)
    if node is None:
        parser.error(f"no node {args.node!r} in {args.fleet}")
    client = httpx.Client(base_url=args.control_plane, timeout=TIMEOUT_S)
    agent = NodeAgent(
        node.id,
        telemetry_source(node, partial(datetime.now, UTC)),
        SubprocessExecutor(args.work_dir),
        HttpControlPlane(client, os.environ["GPUOPS_COLLECTOR_TOKEN"]),
    )
    stop = threading.Event()
    try:
        run_every(agent.step, args.interval, stop)  # on this thread: nothing else to serve
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()
