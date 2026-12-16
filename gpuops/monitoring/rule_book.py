"""All monitoring rules: built-in ones derived from fleet.yaml, and the user's, kept in the RuleStore."""

from gpuops.domain.fleet import FleetDefaults
from gpuops.domain.monitoring import MonitoringRule
from gpuops.monitoring.drafter import RuleDrafter
from gpuops.storage.base import RuleStore


class UnknownRule(Exception):
    pass


class BuiltinRuleProtected(Exception):
    """Built-in rules come from config and can't be deleted."""


def builtin_rules(defaults: FleetDefaults) -> list[MonitoringRule]:
    """The rules every fleet has: a node silent for longer than heartbeat_timeout_s is a critical alert."""
    raise NotImplementedError


class RuleBook:
    def __init__(self, store: RuleStore, drafter: RuleDrafter, builtin: list[MonitoringRule]) -> None:
        self._store = store
        self._drafter = drafter
        self._builtin = builtin

    def list(self) -> list[MonitoringRule]:
        """Built-in rules first, then the user's."""
        raise NotImplementedError

    def add_from_text(self, text: str) -> MonitoringRule:
        """Draft, give it a fresh id, save it as a user rule. InvalidRuleDraft propagates and nothing is saved."""
        raise NotImplementedError

    def delete(self, rule_id: str) -> None:
        """UnknownRule if no rule has that id, BuiltinRuleProtected for a built-in one."""
        raise NotImplementedError
