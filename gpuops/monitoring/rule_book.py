"""All monitoring rules: built-in ones derived from fleet.yaml, and the user's, kept in the RuleStore."""

import uuid

from gpuops.domain.fleet import FleetDefaults
from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.monitoring.drafter import RuleDrafter
from gpuops.storage.base import RuleStore


class UnknownRule(Exception):
    pass


class BuiltinRuleProtected(Exception):
    """Built-in rules come from config and can't be deleted."""


def builtin_rules(defaults: FleetDefaults) -> list[MonitoringRule]:
    """The rules every fleet has: a node silent for longer than heartbeat_timeout_s is a critical alert."""
    silent = Condition(metric="node_heartbeat_age_s", op=">", threshold=defaults.heartbeat_timeout_s)
    return [
        MonitoringRule(
            id="builtin-node-silent",
            name="Node stopped reporting",
            conditions=[silent],
            severity="critical",
            action="notify",
            created_by="builtin",
        )
    ]


class RuleBook:
    def __init__(self, store: RuleStore, drafter: RuleDrafter, builtin: list[MonitoringRule]) -> None:
        self._store = store
        self._drafter = drafter
        self._builtin = builtin

    def list(self) -> list[MonitoringRule]:
        """Built-in rules first, then the user's."""
        return self._builtin + self._store.list()

    def add_from_text(self, text: str) -> MonitoringRule:
        """Draft, give it a fresh id, save it as a user rule. InvalidRuleDraft propagates and nothing is saved."""
        draft = self._drafter.draft(text)
        rule = MonitoringRule(**draft.model_dump(), id=uuid.uuid4().hex[:12], created_by="user")
        self._store.save(rule)
        return rule

    def delete(self, rule_id: str) -> None:
        """UnknownRule if no rule has that id, BuiltinRuleProtected for a built-in one."""
        if any(r.id == rule_id for r in self._builtin):
            raise BuiltinRuleProtected(rule_id)
        if all(r.id != rule_id for r in self._store.list()):
            raise UnknownRule(rule_id)
        self._store.delete(rule_id)
