"""config.yaml: the shipped file loads, relative paths follow the file, and a broken file is refused."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from gpuops.config import load_config
from gpuops.fleet.config import load_fleet

ROOT = Path(__file__).parents[2]
BUDGET = {"max_tool_calls": 4, "timeout_s": 30, "max_tokens": 50_000}


def valid() -> dict[str, Any]:
    return {
        "fleet_file": "fleet.yaml",
        "database": "var/gpuops.db",
        "agent": {
            "incident": {"info": BUDGET, "warning": BUDGET, "critical": BUDGET},
            "question": BUDGET,
            "drafting": BUDGET,
            "daily_tokens": 1_000_000,
        },
        "knowledge": {
            "embeddings_url": "http://localhost:11434/v1",
            "embeddings_model": "nomic-embed-text",
            "dimension": 768,
            "qdrant_url": "http://localhost:6333",
        },
    }


def write(tmp_path: Path, config: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_the_shipped_config_loads_with_its_fleet() -> None:
    config = load_config(ROOT / "config.yaml")
    assert load_fleet(config.fleet_file).nodes
    assert config.agent.incident.keys() == {"info", "warning", "critical"}


def test_relative_paths_are_read_next_to_the_config_file(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, valid()))
    assert config.fleet_file == tmp_path / "fleet.yaml"
    assert config.database == tmp_path / "var" / "gpuops.db"


def test_absolute_paths_stay_as_they_are(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere" / "fleet.yaml"
    config = load_config(write(tmp_path, valid() | {"fleet_file": str(elsewhere)}))
    assert config.fleet_file == elsewhere


def test_sections_left_out_take_their_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, valid()))
    assert config.server.port > 0
    assert config.server.tick_interval_s > 0
    assert config.decisions.fast  # every need has a chain
    assert not config.knowledge.docling
    assert config.llm.max_output_tokens > 0  # every answer is capped
    assert config.knowledge.embeddings_timeout_s >= 120  # a cold Ollama takes longer than 30 s to load the model


@pytest.mark.parametrize("missing", ["fleet_file", "database", "agent", "knowledge"])
def test_a_config_without_a_required_section_is_refused(tmp_path: Path, missing: str) -> None:
    config = valid()
    del config[missing]
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, config))


def test_a_bad_value_is_refused(tmp_path: Path) -> None:
    config = valid()
    config["knowledge"]["dimension"] = 0
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, config))
