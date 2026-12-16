"""Telemetry of a Linux machine reached over SSH: nvidia-smi for the GPUs, free and vmstat for the host."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import SshConfig
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource

RunRemote = Callable[[str], str]  # runs a shell command on the node and returns its stdout


def ssh_runner(ssh: SshConfig) -> RunRemote:
    """Runs commands through the system `ssh` client, with the node's key and no password prompt."""
    raise NotImplementedError


class SshSource(TelemetrySource):
    def __init__(self, node_id: str, clock: Callable[[], datetime], run_remote: RunRemote) -> None:
        self._node_id = node_id
        self._clock = clock
        self._run_remote = run_remote

    def sample(self) -> TelemetryBatch | None:
        """Never None: a live machine has no end. Raises when the node can't be reached."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
