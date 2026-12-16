"""Reading fleet.yaml. The control plane refuses to start when it doesn't validate."""

from pathlib import Path

import yaml

from gpuops.domain.fleet import FleetConfig


def load_fleet(path: Path) -> FleetConfig:
    """Parse and validate the file. Raises pydantic.ValidationError when it is invalid."""
    return FleetConfig.model_validate(yaml.safe_load(path.read_text()))
