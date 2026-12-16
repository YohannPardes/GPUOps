"""The helper a GPU job imports to support checkpoints. It talks to the node agent through files only,
so it has no dependencies and works the same on Windows and Linux.

    from gpuops_job import checkpoint, resume_dir

    for epoch in range(start_epoch, n_epochs):
        train_one_epoch()
        checkpoint(save_and_stop=lambda: torch.save(state, resume_dir() / "last.pt"), progress=epoch / n_epochs)

A job that never calls checkpoint() is simply waited for.
"""

import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

# Set by the node agent when it starts the job.
STOP_FILE_ENV = "GPUOPS_STOP_FILE"  # appears when the control plane asks the job to stop
STATE_FILE_ENV = "GPUOPS_STATE_FILE"  # the job writes its progress and last checkpoint time here
RESUME_DIR_ENV = "GPUOPS_RESUME_DIR"  # the same folder on every run of the job

CHECKPOINTED_EXIT_CODE = 75  # "saved and stopped on request": the node agent reports it as checkpointed


class JobState(NamedTuple):
    """What the job last recorded in its state file."""

    progress: float | None = None
    checkpoint_at: datetime | None = None


def checkpoint(save_and_stop: Callable[[], None], progress: float | None = None) -> None:
    """Call at every point where the job could stop safely. Records progress and the checkpoint time in the
    state file; if a stop was requested, calls save_and_stop and exits with CHECKPOINTED_EXIT_CODE.
    Outside GPUOps (no environment set) it does nothing, so the script still runs on its own."""
    state_file, stop_file = os.environ.get(STATE_FILE_ENV), os.environ.get(STOP_FILE_ENV)
    if state_file:
        state = {"progress": progress, "checkpoint_at": datetime.now(UTC).isoformat()}
        tmp = Path(state_file + ".tmp")
        try:
            tmp.write_text(json.dumps(state))
            tmp.replace(state_file)  # atomic, so the node agent never reads half a file
        except OSError:
            pass  # e.g. Windows refuses while the node agent reads it: the next checkpoint records it
    if stop_file and Path(stop_file).exists():
        save_and_stop()
        sys.exit(CHECKPOINTED_EXIT_CODE)


def resume_dir() -> Path:
    """Where to save and load checkpoints; it exists. Load from it at start-up when it holds one.
    Outside GPUOps it is ./checkpoints."""
    path = Path(os.environ.get(RESUME_DIR_ENV) or Path.cwd() / "checkpoints")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_state(path: Path) -> JobState:
    """For the node agent: the job's state file, or an empty JobState if it doesn't exist yet or can't be read
    right now (Windows can refuse while the job replaces it)."""
    try:
        state = json.loads(path.read_text())
        at = state.get("checkpoint_at")
        return JobState(state.get("progress"), datetime.fromisoformat(at) if at else None)
    except (OSError, ValueError):
        return JobState()
