"""The rule book: built-in rules from fleet.yaml plus the user's plain-language rules."""

import pytest

from gpuops.domain.fleet import FleetDefaults
from gpuops.monitoring.drafter import InvalidRuleDraft, RuleDrafter
from gpuops.monitoring.rule_book import BuiltinRuleProtected, RuleBook, UnknownRule, builtin_rules
from tests.fakes import FakeLlm, InMemoryNodeStore, InMemoryRuleStore
from tests.modules.samples import node
from tests.modules.test_rule_drafter import answer

DEFAULTS = FleetDefaults(vram_reserve_gb=2, heartbeat_timeout_s=15)


def book(*answers: dict[str, object]) -> RuleBook:
    drafter = RuleDrafter(FakeLlm(answers=list(answers)))
    return RuleBook(
        InMemoryRuleStore(), drafter, builtin_rules(DEFAULTS), InMemoryNodeStore(node("ws", gpus=2), node("lab"))
    )


def test_the_builtin_heartbeat_rule_follows_the_fleet_timeout() -> None:
    [heartbeat] = builtin_rules(DEFAULTS)

    assert heartbeat.created_by == "builtin"
    assert heartbeat.severity == "critical"
    [condition] = heartbeat.conditions
    assert (condition.metric, condition.op, condition.threshold) == ("node_heartbeat_age_s", ">", 15)


def test_a_rule_from_text_is_saved_as_a_user_rule_with_its_own_id() -> None:
    rules = book(answer())

    first, second = rules.add_from_text("hot"), rules.add_from_text("hot again")

    assert first.created_by == second.created_by == "user"
    assert first.name == "GPU running hot"
    assert first.id != second.id
    assert [r.created_by for r in rules.list()] == ["builtin", "user", "user"]


def test_a_draft_that_does_not_validate_saves_nothing() -> None:
    rules = book(answer(metric="gpu_vibes"))

    with pytest.raises(InvalidRuleDraft):
        rules.add_from_text("vibes")

    assert [r.created_by for r in rules.list()] == ["builtin"]


def test_a_user_rule_can_be_deleted_but_not_a_builtin_or_unknown_one() -> None:
    rules = book(answer())
    mine = rules.add_from_text("hot")
    [builtin] = builtin_rules(DEFAULTS)

    rules.delete(mine.id)
    assert mine.id not in [r.id for r in rules.list()]
    with pytest.raises(BuiltinRuleProtected):
        rules.delete(builtin.id)
    with pytest.raises(UnknownRule):
        rules.delete(mine.id)


@pytest.mark.parametrize(
    ("scope", "valid"),
    [
        ({"node_id": "ws", "gpu_index": 1}, True),
        ({"gpu_index": 1}, True),  # GPU 1 of any node that has one
        ({"node_id": "nope"}, False),
        ({"node_id": "lab", "gpu_index": 1}, False),
        ({"gpu_index": 5}, False),
    ],
)
def test_a_draft_must_name_nodes_and_gpus_of_the_fleet(scope: dict[str, object], valid: bool) -> None:
    rules = book(answer() | scope)

    if valid:
        assert rules.add_from_text("hot").created_by == "user"
    else:
        with pytest.raises(InvalidRuleDraft):
            rules.add_from_text("hot")
        assert [r.created_by for r in rules.list()] == ["builtin"]


@pytest.mark.parametrize("threshold", [-5, 150])
def test_a_percentage_outside_0_to_100_is_refused(threshold: float) -> None:
    pct = answer() | {"conditions": [{"metric": "gpu_utilization_pct", "op": ">", "threshold": threshold}]}

    with pytest.raises(InvalidRuleDraft):
        book(pct).add_from_text("busy")
