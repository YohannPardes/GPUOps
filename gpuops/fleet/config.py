"""Reading fleet.yaml. The control plane refuses to start when it doesn't validate."""

from pathlib import Path

import yaml

from gpuops.domain.fleet import FleetConfig


def load_fleet(path: Path) -> FleetConfig:
    """Parse and validate the file. Raises pydantic.ValidationError when it is invalid.
    A relative replay_file is read next to the fleet file, not from wherever the process started."""
    fleet = FleetConfig.model_validate(yaml.safe_load(path.read_text()))
    for node in fleet.nodes:
        if node.replay_file is not None:
            node.replay_file = str(path.parent / node.replay_file)  # an absolute replay_file stays as it is
    return fleet
