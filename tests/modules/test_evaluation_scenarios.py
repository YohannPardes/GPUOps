from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from evaluation.scenario import Category, Scenario, load_scenarios
from tests.modules.evaluation_world import FLEET, ROOT, SCENARIOS


def test_the_bundled_scenarios_cover_every_category_on_the_bundled_fleet() -> None:
    gpus = {n.id: {g.index for g in n.gpus} for n in FLEET.nodes}
    for s in SCENARIOS.values():
        for load in s.loads:
            assert {g.index for g in load.gpus} <= gpus[load.node_id], s.id
        if s.expected_node_id:
            assert s.expected_node_id in gpus, s.id
        if s.expected_gpu_index is not None:
            assert s.expected_node_id and s.expected_gpu_index in gpus[s.expected_node_id], s.id
    assert len(SCENARIOS) >= 12
    assert {s.expected_category for s in SCENARIOS.values()} == set(get_args(Category))
    assert len(load_scenarios(ROOT / "scenarios.yaml")) == len(SCENARIOS)  # ids are unique


def test_duplicate_scenario_ids_are_refused(tmp_path: Path) -> None:
    one = "{id: twice, description: d, alert: {node_id: workstation, message: m}, expected_category: node_offline}"
    (tmp_path / "s.yaml").write_text(f"scenarios: [{one}, {one}]")
    with pytest.raises(ValueError, match="twice"):
        load_scenarios(tmp_path / "s.yaml")


def test_a_scenario_has_exactly_one_trigger() -> None:
    with pytest.raises(ValidationError):
        Scenario(id="none", description="d", expected_category="node_offline")
