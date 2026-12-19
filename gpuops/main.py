"""The production entry point: the API on uvicorn, the tick and the Telegram chat bot on background threads.

uv run --env-file .env python -m gpuops.main --config config.yaml
"""

import argparse
import logging
import os
from functools import partial
from pathlib import Path

import uvicorn

from gpuops.config import load_config
from gpuops.container import build_dependencies, build_system
from gpuops.fleet.config import load_fleet
from gpuops.loops import Loop, run, run_every


def main(argv: list[str] | None = None) -> None:
    """Load config.yaml and fleet.yaml, build the system from them and the environment, and run it."""
    parser = argparse.ArgumentParser(prog="gpuops", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # not a line per request

    config = load_config(args.config)
    fleet = load_fleet(config.fleet_file)
    env = os.environ
    config.database.parent.mkdir(parents=True, exist_ok=True)
    deps = build_dependencies(config, fleet, env)
    system = build_system(
        fleet,
        config.database,
        env["GPUOPS_COLLECTOR_TOKEN"],
        deps,
        config.agent,
        config.scheduling,
        config.decisions,
        config.triage,
    )
    server = config.server
    serve = partial(uvicorn.run, system.api, host=server.host, port=server.port)
    loops: list[Loop] = [partial(run_every, system.tick, server.tick_interval_s)]
    if deps.chat_bot is not None:
        loops.append(deps.chat_bot.run)
    run(serve, loops)


if __name__ == "__main__":
    main()
