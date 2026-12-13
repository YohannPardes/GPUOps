"""The helper a GPU job imports to support checkpoints. It talks to the node agent through files only,
so it has no dependencies and works the same on Windows and Linux.

    from gpuops_job import checkpoint, resume_dir

    for epoch in range(start_epoch, n_epochs):
        train_one_epoch()
        checkpoint(save_and_stop=lambda: torch.save(state, resume_dir() / "last.pt"), progress=epoch / n_epochs)

A job that never calls checkpoint() is simply waited for.
"""

from collections.abc import Callable
from pathlib import Path

# Set by the node agent when it starts the job.
STOP_FILE_ENV = "GPUOPS_STOP_FILE"  # appears when the control plane asks the job to stop
STATE_FILE_ENV = "GPUOPS_STATE_FILE"  # the job writes its progress and last checkpoint time here
RESUME_DIR_ENV = "GPUOPS_RESUME_DIR"  # the same folder on every run of the job

CHECKPOINTED_EXIT_CODE = 75  # "saved and stopped on request": the node agent reports it as checkpointed


def checkpoint(save_and_stop: Callable[[], None], progress: float | None = None) -> None:
    """Call at every point where the job could stop safely. Records progress; if a stop was requested,
    calls save_and_stop and exits with CHECKPOINTED_EXIT_CODE."""
    raise NotImplementedError


def resume_dir() -> Path:
    """Where to save and load checkpoints. Load from it at start-up when it holds one."""
    raise NotImplementedError
