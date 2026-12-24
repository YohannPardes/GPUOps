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


def test_the_environment_can_say_where_the_services_are(tmp_path: Path) -> None:
    """Inside Docker Compose, Qdrant and Ollama have other addresses than on the host."""
    env = {"GPUOPS_QDRANT_URL": "http://qdrant:6333", "GPUOPS_EMBEDDINGS_URL": "http://embeddings/v1"}
    knowledge = load_config(write(tmp_path, valid()), env).knowledge
    assert (knowledge.qdrant_url, knowledge.embeddings_url) == ("http://qdrant:6333", "http://embeddings/v1")


@pytest.mark.parametrize("env", [{}, {"GPUOPS_QDRANT_URL": "", "GPUOPS_EMBEDDINGS_URL": ""}])
def test_without_them_the_file_decides(tmp_path: Path, env: dict[str, str]) -> None:
    knowledge = load_config(write(tmp_path, valid()), env).knowledge
    assert knowledge.qdrant_url == valid()["knowledge"]["qdrant_url"]
    assert knowledge.embeddings_url == valid()["knowledge"]["embeddings_url"]


def test_the_shipped_config_expects_the_services_on_this_machine() -> None:
    knowledge = load_config(ROOT / "config.yaml", {}).knowledge
    assert "localhost" in knowledge.qdrant_url
    assert "localhost" in knowledge.embeddings_url
