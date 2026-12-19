from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from evaluation.scenario import SETS, Category, Scenario, load_scenarios, load_sets
from gpuops.domain.monitoring import Severity
from tests.modules.evaluation_world import FLEET, ROOT, SCENARIOS


@pytest.mark.parametrize("name", list(SETS))
def test_each_bundled_set_covers_every_category_on_the_bundled_fleet(name: str) -> None:
    gpus = {n.id: {g.index for g in n.gpus} for n in FLEET.nodes}
    scenarios = {s.id: s for s in load_sets(ROOT, [name])[name]}
    for s in scenarios.values():
        for load in s.loads:
            assert {g.index for g in load.gpus} <= gpus[load.node_id], s.id
        if s.expected_node_id:
            assert s.expected_node_id in gpus, s.id
        if s.expected_gpu_index is not None:
            assert s.expected_node_id and s.expected_gpu_index in gpus[s.expected_node_id], s.id
    assert len(scenarios) >= 15
    assert {s.expected_category for s in scenarios.values()} == set(get_args(Category))


@pytest.mark.parametrize("name", list(SETS))
def test_each_bundled_set_spans_every_severity_and_has_several_false_alarms(name: str) -> None:
    scenarios = load_sets(ROOT, [name])[name]
    assert {s.severity for s in scenarios} == set(get_args(Severity))
    assert sum(s.expected_category == "insufficient_evidence" for s in scenarios) >= 3


def test_the_two_sets_hold_about_thirty_scenarios_split_evenly() -> None:
    dev, test = load_sets(ROOT, ["dev", "test"]).values()
    assert 28 <= len(dev) + len(test) <= 34
    assert abs(len(dev) - len(test)) <= 2


def test_the_held_out_set_shares_no_scenario_with_the_dev_set() -> None:
    sets = load_sets(ROOT, ["dev", "test"])
    assert [s.id for s in sets["dev"]] == list(SCENARIOS)
    dev, test = ({(s.description, str(s.alert), str(s.failed_job)) for s in sets[n]} for n in ("dev", "test"))
    assert not dev & test


def test_an_id_in_two_sets_is_refused(tmp_path: Path) -> None:
    one = "{id: twice, description: d, alert: {node_id: workstation, message: m}, expected_category: node_offline}"
    for file in SETS.values():
        (tmp_path / file).write_text(f"scenarios: [{one}]")
    with pytest.raises(ValueError, match="twice"):
        load_sets(tmp_path, ["dev", "test"])


def test_duplicate_scenario_ids_are_refused(tmp_path: Path) -> None:
    one = "{id: twice, description: d, alert: {node_id: workstation, message: m}, expected_category: node_offline}"
    (tmp_path / "s.yaml").write_text(f"scenarios: [{one}, {one}]")
    with pytest.raises(ValueError, match="twice"):
        load_scenarios(tmp_path / "s.yaml")


def test_a_scenario_has_exactly_one_trigger() -> None:
    with pytest.raises(ValidationError):
        Scenario(id="none", description="d", expected_category="node_offline")
