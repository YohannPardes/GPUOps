"""The rule book: built-in rules from fleet.yaml plus the user's plain-language rules."""

import pytest

from gpuops.domain.fleet import FleetDefaults
from gpuops.monitoring.drafter import InvalidRuleDraft, RuleDrafter
from gpuops.monitoring.rule_book import BuiltinRuleProtected, RuleBook, UnknownRule, builtin_rules
from tests.fakes import FakeLlm, InMemoryRuleStore
from tests.modules.test_rule_drafter import answer

DEFAULTS = FleetDefaults(vram_reserve_gb=2, heartbeat_timeout_s=15)


def book(*answers: dict[str, object]) -> RuleBook:
    drafter = RuleDrafter(FakeLlm(answers=list(answers)))
    return RuleBook(InMemoryRuleStore(), drafter, builtin_rules(DEFAULTS))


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
