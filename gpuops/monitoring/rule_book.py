"""All monitoring rules: built-in ones derived from fleet.yaml, and the user's, kept in the RuleStore."""

import uuid

from gpuops.domain.fleet import FleetDefaults
from gpuops.domain.monitoring import Condition, MonitoringRule, RuleDraft
from gpuops.storage.base import NodeStore, RuleStore


class UnknownRule(Exception):
    """No rule has that id."""


class RuleOutOfFleet(ValueError):
    """The rule names a node or GPU the fleet doesn't have, so it would never fire."""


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
    """The one place rules are listed, added and deleted. `nodes` is the fleet a new rule must refer to."""

    def __init__(self, store: RuleStore, builtin: list[MonitoringRule], nodes: NodeStore) -> None:
        self._store = store
        self._nodes = nodes
        self._builtin = builtin

    def list(self) -> list[MonitoringRule]:
        """Built-in rules first, then the user's."""
        return self._builtin + self._store.list()

    def add(self, draft: RuleDraft) -> MonitoringRule:
        """Give a draft (from the agent, or a create_monitoring_rule action) a fresh id and save it as a user rule.
        RuleOutOfFleet for a node or GPU the fleet doesn't have, and nothing is saved."""
        self._check_scope(draft)
        rule = MonitoringRule(**draft.model_dump(), id=uuid.uuid4().hex[:12], created_by="user")
        self._store.save(rule)
        return rule

    def _check_scope(self, draft: RuleDraft) -> None:
        """A rule about a node or GPU the fleet doesn't have would never fire: refuse it."""
        gpus = {n.id: {g.index for g in n.gpus} for n in self._nodes.list()}
        if draft.node_id is not None and draft.node_id not in gpus:
            raise RuleOutOfFleet(f"no node {draft.node_id!r} in the fleet")
        scope = [gpus[draft.node_id]] if draft.node_id is not None else gpus.values()
        if draft.gpu_index is not None and not any(draft.gpu_index in indices for indices in scope):
            raise RuleOutOfFleet(f"no GPU {draft.gpu_index} on {draft.node_id or 'any node'}")

    def delete(self, rule_id: str) -> None:
        """UnknownRule if no rule has that id, BuiltinRuleProtected for a built-in one."""
        if any(r.id == rule_id for r in self._builtin):
            raise BuiltinRuleProtected(rule_id)
        if all(r.id != rule_id for r in self._store.list()):
            raise UnknownRule(rule_id)
        self._store.delete(rule_id)
