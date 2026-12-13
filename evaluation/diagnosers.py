"""The four configurations compared in the evaluation, behind one interface."""

from abc import ABC, abstractmethod

from evaluation.scenario import Scenario
from gpuops.domain.incidents import IncidentReport


class Diagnoser(ABC):
    name: str  # "A_rules", "B_llm", "C_llm_rag", "D_agent"

    @abstractmethod
    def diagnose(self, scenario: Scenario) -> IncidentReport: ...
