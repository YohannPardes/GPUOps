"""Reading fleet.yaml. The control plane refuses to start when it doesn't validate."""

from pathlib import Path

from gpuops.domain.fleet import FleetConfig


def load_fleet(path: Path) -> FleetConfig:
    """Parse and validate the file. Raises pydantic.ValidationError when it is invalid."""
    raise NotImplementedError
