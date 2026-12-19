"""The four configurations compared in the evaluation, behind one interface.

A_rules: the deterministic layer alone (monitoring rules and a log pattern), no LLM.
B_llm: one structured LLM call on a summary of the telemetry and the trigger, no knowledge, no tools.
C_llm_rag: B plus the knowledge base hits for the trigger.
D_agent: the GPUOps agent, investigating with its tools.
"""

from abc import ABC, abstractmethod

from evaluation.case import Case
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import IncidentReport
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import TokenLedger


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
        raise NotImplementedError


class PromptDiagnoser(Diagnoser):
    """One structured call on a telemetry summary and the trigger; with `use_knowledge`, the knowledge base's hits
    for the trigger too. Evidence may only cite the summary, the job log or a retrieved document."""

    def __init__(self, llm: LlmProvider, use_knowledge: bool) -> None:
        self.name = "C_llm_rag" if use_knowledge else "B_llm"
        self._llm = llm
        self._use_knowledge = use_knowledge

    def diagnose(self, case: Case) -> IncidentReport:
        raise NotImplementedError


class AgentDiagnoser(Diagnoser):
    """The GPUOps agent investigating the trigger with its tools on the case's backend."""

    name = "D_agent"

    def __init__(self, llm: LlmProvider, limits: AgentLimits, ledger: TokenLedger | None = None) -> None:
        """`ledger`: the one `llm` is already metered on, if any."""
        self._llm = llm
        self._limits = limits
        self._ledger = ledger

    def diagnose(self, case: Case) -> IncidentReport:
        raise NotImplementedError
