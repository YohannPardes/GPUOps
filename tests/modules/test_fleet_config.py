"""fleet.yaml: the real file loads, and every broken reference is refused before the control plane starts."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from gpuops.fleet.config import load_fleet

ROOT = Path(__file__).parents[2]


def valid() -> dict[str, Any]:
    return {
        "gpu_models": {"rtx-5090": {"name": "NVIDIA GeForce RTX 5090", "vram_gb": 32, "power_limit_w": 575}},
        "defaults": {"vram_reserve_gb": 2, "heartbeat_timeout_s": 15},
        "nodes": [{"id": "ws", "kind": "local", "source": "nvml", "gpus": [{"index": 0, "model": "rtx-5090"}]}],
        "cloud": {"max_nodes": 1, "max_cost_per_hour": 3, "idle_stop_minutes": 15, "providers": {}},
    }


def write(tmp_path: Path, fleet: dict[str, Any]) -> Path:
    path = tmp_path / "fleet.yaml"
    path.write_text(yaml.safe_dump(fleet))
    return path


@pytest.mark.parametrize("path", [ROOT / "fleet.yaml", ROOT / "tests" / "e2e" / "fleet.yaml"])
def test_the_shipped_fleet_files_load(path: Path) -> None:
    fleet = load_fleet(path)
    assert fleet.nodes
    assert all(gpu.model in fleet.gpu_models for node in fleet.nodes for gpu in node.gpus)


def test_a_minimal_fleet_loads(tmp_path: Path) -> None:
    fleet = load_fleet(write(tmp_path, valid()))
    assert [n.id for n in fleet.nodes] == ["ws"]
    assert fleet.gpu_models["rtx-5090"].vram_gb == 32


def test_a_relative_replay_file_is_found_next_to_fleet_yaml(tmp_path: Path) -> None:
    fleet = valid()
    fleet["nodes"][0] |= {"source": "replay", "replay_file": "replays/ws.jsonl"}

    loaded = load_fleet(write(tmp_path, fleet))

    assert loaded.nodes[0].replay_file == str(tmp_path / "replays" / "ws.jsonl")


def _unknown_gpu_model(f: dict[str, Any]) -> None:
    f["nodes"][0]["gpus"][0]["model"] = "rtx-9999"


def _duplicate_node(f: dict[str, Any]) -> None:
    f["nodes"].append(dict(f["nodes"][0]))


def _duplicate_gpu_index(f: dict[str, Any]) -> None:
    f["nodes"][0]["gpus"].append({"index": 0, "model": "rtx-5090"})


def _ssh_without_settings(f: dict[str, Any]) -> None:
    f["nodes"][0]["source"] = "ssh"


def _ssh_to_windows(f: dict[str, Any]) -> None:
    f["nodes"][0] |= {"source": "ssh", "os": "windows", "ssh": {"host": "h", "user": "u", "key_file": "k"}}


def _replay_without_file(f: dict[str, Any]) -> None:
    f["nodes"][0]["source"] = "replay"


def _unknown_allowed_cloud_model(f: dict[str, Any]) -> None:
    f["cloud"]["providers"]["runpod"] = {"allowed_models": ["rtx-9999"]}


def _unknown_offer_model(f: dict[str, Any]) -> None:
    f["cloud"]["providers"]["simulated"] = {"offers": [{"model": "rtx-9999", "gpus": 1, "cost_per_hour": 1}]}


def _missing_section(f: dict[str, Any]) -> None:
    del f["defaults"]


@pytest.mark.parametrize(
    "break_it",
    [
        _unknown_gpu_model,
        _duplicate_node,
        _duplicate_gpu_index,
        _ssh_without_settings,
        _ssh_to_windows,
        _replay_without_file,
        _unknown_allowed_cloud_model,
        _unknown_offer_model,
        _missing_section,
    ],
)
def test_an_invalid_fleet_is_refused(tmp_path: Path, break_it: Any) -> None:
    fleet = valid()
    break_it(fleet)
    with pytest.raises(ValidationError):
        load_fleet(write(tmp_path, fleet))
