"""Runs every diagnoser on every scenario and scores the reports."""

from evaluation.case import CaseMaker
from evaluation.diagnosers import Diagnoser
from evaluation.scenario import Scenario
from evaluation.scoring import Score
from gpuops.llm.metering import TokenLedger


def run(
    diagnosers: list[Diagnoser],
    scenarios: list[Scenario],
    make_case: CaseMaker,
    repeats: int = 1,
    ledger: TokenLedger | None = None,
) -> list[Score]:
    """Each repeat of each scenario gets a fresh case per diagnoser. A diagnoser that raises is scored as failed
    and the run goes on. With `ledger` (the one the LLM is metered on), each score has the tokens it spent."""
    raise NotImplementedError
