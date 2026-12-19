"""The four configurations compared in the evaluation, behind one interface.

A_rules: the deterministic layer alone (monitoring rules and a log pattern), no LLM.
B_llm: one structured LLM call on a summary of the telemetry and the trigger, no knowledge, no tools.
C_llm_rag: B plus the knowledge base hits for the trigger, and the lessons it wrote about past mistakes, if any.
D_agent: the GPUOps agent, investigating with its tools.
"""

import json
import re
from abc import ABC, abstractmethod
from datetime import timedelta
from statistics import mean
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.case import EVERY_S, Case
from gpuops.agent.agent import Agent
from gpuops.agent.grounding import ground
from gpuops.agent.loop import Trace, ask_structured
from gpuops.agent.prompts import CATEGORIES
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import Evidence, Finding, IncidentCategory, IncidentReport
from gpuops.domain.jobs import Job
from gpuops.domain.knowledge import Hit
from gpuops.domain.monitoring import Condition, MonitoringRule, Severity
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import TokenLedger
from gpuops.monitoring.rule_book import builtin_rules
from gpuops.monitoring.rule_engine import RuleEngine

WINDOW = timedelta(minutes=15)  # the telemetry every diagnoser may look at
OOM_LOG = re.compile(r"out of memory", re.IGNORECASE)
TELEMETRY, JOB_LOG = "telemetry", "job_log"  # what B and C may cite, besides retrieved documents
MB_PER_GB = 1024
LESSONS = 2  # lessons C sees, on top of its knowledge hits

PROMPT = (
    "You diagnose GPU fleet incidents from the facts given. Set node_id and gpu_index to where the problem is. "
    f"Cite evidence only from these sources: '{TELEMETRY}' (the telemetry summary), '{JOB_LOG}' (the failed job's "
    "log) or the id of a knowledge document given to you. Lessons are notes you wrote about your own past "
    "mistakes. If the facts don't establish a cause, set insufficient_evidence. " + CATEGORIES
)


class Diagnoser(ABC):
    name: str  # "A_rules", "B_llm", "C_llm_rag", "D_agent"

    @abstractmethod
    def diagnose(self, case: Case) -> IncidentReport:
        """A report on the case's trigger, with every claim grounded in what the diagnoser really saw.
        AgentUnavailable when an LLM is needed and fails."""


class RulesDiagnoser(Diagnoser):
    """Monitoring rules over the case's telemetry, plus a CUDA out-of-memory pattern on a failed job's log. The
    first finding on the trigger's node wins; none is insufficient evidence."""

    name = "A_rules"

    def diagnose(self, case: Case) -> IncidentReport:
        node_id, gpu_index = _about(case)
        if isinstance(case.trigger, Job) and (line := next(filter(OOM_LOG.search, case.trigger.log_tail), None)):
            return _report(case, _found("cuda_oom", node_id, gpu_index, _severity(case), "oom-log-pattern", line))
        rules = _rules(case)  # in priority order
        priority = list(rules)
        telemetry = {n.id: case.backend.metrics.recent(n.id, case.now - WINDOW) for n in case.backend.nodes.list()}
        anomalies = RuleEngine(max_gap_s=3 * EVERY_S).evaluate(
            [rule for rule, _ in rules.values()], telemetry, set(), case.now
        )
        # the trigger's node first, then the most specific rule
        anomalies.sort(key=lambda a: (a.node_id != node_id, priority.index(a.rule_id)))
        if not anomalies:
            return _report(case, _nothing(node_id, gpu_index, _severity(case)))
        a = anomalies[0]
        seen = f"{a.message}: {a.observed}"
        return _report(case, _found(rules[a.rule_id][1], a.node_id, a.gpu_index, a.severity, a.rule_id, seen))


class PromptDiagnoser(Diagnoser):
    """One structured call on a telemetry summary and the trigger; with `use_knowledge`, the knowledge base's hits
    for the trigger too. Evidence may only cite the summary, the job log or a retrieved document."""

    def __init__(self, llm: LlmProvider, use_knowledge: bool, timeout_s: float = 180) -> None:
        self.name = "C_llm_rag" if use_knowledge else "B_llm"
        self._llm = llm
        self._use_knowledge = use_knowledge
        self._timeout_s = timeout_s

    def diagnose(self, case: Case) -> IncidentReport:
        telemetry = summarize_telemetry(case)
        facts = [json.dumps({"trigger": case.trigger.model_dump(mode="json"), "telemetry": telemetry})]
        trace = Trace(tools_called={TELEMETRY, JOB_LOG} if isinstance(case.trigger, Job) else {TELEMETRY})
        if self._use_knowledge:
            query = _query(case, telemetry)
            hits = case.backend.knowledge.search(query)
            # lessons are searched apart, so the runbooks can't crowd them out
            seen = {h.chunk.id for h in hits}
            hits += [
                h for h in case.backend.knowledge.search(query, LESSONS, {"kind": "lesson"}) if h.chunk.id not in seen
            ]
            trace.docs_retrieved.update(h.chunk.metadata.doc_id for h in hits)
            facts += [f"{_label(h)} {h.chunk.metadata.doc_id}:\n{h.chunk.text}" for h in hits]
        messages = [SystemMessage(PROMPT), HumanMessage("\n\n".join(facts))]
        finding = ask_structured(self._llm, Finding, messages, self._timeout_s)
        return ground(_report(case, finding or _nothing(*_about(case), _severity(case))), trace)


class AgentDiagnoser(Diagnoser):
    """The GPUOps agent investigating the trigger with its tools on the case's backend."""

    name = "D_agent"

    def __init__(self, llm: LlmProvider, limits: AgentLimits, ledger: TokenLedger | None = None) -> None:
        """`ledger`: the one `llm` is already metered on, if any."""
        self._llm = llm
        self._limits = limits
        self._ledger = ledger

    def diagnose(self, case: Case) -> IncidentReport:
        return Agent(self._llm, case.backend, self._limits, self._ledger).investigate(case.trigger)


def summarize_telemetry(case: Case) -> list[dict[str, Any]]:
    """Per node over the window: status, how long ago it last reported, CPU, and per GPU the spread of each
    reading and every throttle reason seen."""
    nodes = []
    for node in case.backend.nodes.list():
        batches = case.backend.metrics.recent(node.id, case.now - WINDOW)
        summary: dict[str, Any] = {"node_id": node.id, "kind": node.kind, "status": node.status}
        if batches:
            summary["last_report_s_ago"] = (case.now - batches[-1].collected_at).total_seconds()
            summary["cpu_pct"] = _spread([b.system.cpu_pct for b in batches])
            summary["gpus"] = []
            for index in [g.index for g in batches[-1].gpus]:
                gpu = [g for b in batches for g in b.gpus if g.index == index]
                memory = [g.memory_used_mb / MB_PER_GB for g in gpu]
                summary["gpus"].append(
                    {
                        "index": index,
                        "utilization_pct": _spread([g.utilization_pct for g in gpu]),
                        "memory_used_gb": {"first": round(memory[0], 1), "last": round(memory[-1], 1)}
                        | _spread(memory),
                        "memory_total_gb": gpu[-1].memory_total_mb / MB_PER_GB,
                        "temperature_c": _spread([g.temperature_c for g in gpu]),
                        "power_w": _spread([g.power_w for g in gpu]),
                        "throttle_reasons": sorted({r for g in gpu for r in g.throttle_reasons}),
                    }
                )
        nodes.append(summary)
    return nodes


def _spread(values: list[float]) -> dict[str, float]:
    return {"min": round(min(values), 1), "mean": round(mean(values), 1), "max": round(max(values), 1)}


def _label(hit: Hit) -> str:
    return "Lesson from your past mistakes" if hit.chunk.metadata.kind == "lesson" else "Knowledge document"


def _query(case: Case, telemetry: list[dict[str, Any]]) -> str:
    """What C searches for: the trigger's words, plus every throttle reason the telemetry shows."""
    words = case.trigger.message if not isinstance(case.trigger, Job) else " ".join(case.trigger.log_tail)
    reasons = {r for node in telemetry for gpu in node.get("gpus", []) for r in gpu["throttle_reasons"]}
    return " ".join([words, *sorted(reasons)])


def _rules(case: Case) -> dict[str, tuple[MonitoringRule, IncidentCategory]]:
    """The rules A knows, most specific first, with the category each one points to."""

    def rule(rule_id: str, *conditions: Condition) -> MonitoringRule:
        return MonitoringRule(
            id=rule_id,
            name=rule_id,
            conditions=list(conditions),
            severity="warning",
            action="investigate",
            created_by="builtin",
        )

    def cond(metric: Any, op: Any, threshold: float, for_s: float = 120) -> Condition:
        return Condition(metric=metric, op=op, threshold=threshold, for_s=for_s)

    throttled = cond("gpu_throttled", ">=", 1)
    rules: list[tuple[MonitoringRule, IncidentCategory]] = [
        *((r, "node_offline") for r in builtin_rules(case.fleet.defaults)),
        (rule("gpu-hot-throttled", cond("gpu_temperature_c", ">=", 85), throttled), "thermal_throttling"),
        (rule("gpu-cool-throttled", cond("gpu_temperature_c", "<", 85), throttled), "power_throttling"),
        (rule("vram-near-full", cond("gpu_memory_used_pct", ">=", 95, for_s=30)), "cuda_oom"),
        (
            rule("gpu-starved-by-cpu", cond("cpu_pct", ">=", 90), cond("gpu_utilization_pct", "<=", 40)),
            "cpu_bottleneck",
        ),
    ]
    return {r.id: (r, category) for r, category in rules}


def _about(case: Case) -> tuple[str | None, int | None]:
    """The node and GPU the trigger is about."""
    trigger = case.trigger
    if isinstance(trigger, Job):
        placement = trigger.placement
        return (placement.node_id, placement.gpu_indices[0]) if placement and placement.gpu_indices else (None, None)
    return trigger.node_id, trigger.gpu_index


def _severity(case: Case) -> Severity:
    return "critical" if isinstance(case.trigger, Job) else case.trigger.severity


def _found(
    category: IncidentCategory, node_id: str | None, gpu_index: int | None, severity: Severity, source: str, seen: str
) -> Finding:
    return Finding(
        node_id=node_id,
        gpu_index=gpu_index,
        category=category,
        severity=severity,
        symptoms=[seen],
        hypotheses=[],
        probable_root_cause=None,
        evidence=[Evidence(source=source, observation=seen)],
        knowledge_sources=[],
        confidence="medium",
        insufficient_evidence=False,
    )


def _nothing(node_id: str | None, gpu_index: int | None, severity: Severity) -> Finding:
    return Finding(
        node_id=node_id,
        gpu_index=gpu_index,
        category="unknown",
        severity=severity,
        symptoms=[],
        hypotheses=[],
        probable_root_cause=None,
        evidence=[],
        knowledge_sources=[],
        confidence="low",
        insufficient_evidence=True,
    )


def _report(case: Case, finding: Finding) -> IncidentReport:
    return IncidentReport(**finding.model_dump(), incident_id=f"EVAL-{uuid4().hex[:8]}", created_at=case.now)
