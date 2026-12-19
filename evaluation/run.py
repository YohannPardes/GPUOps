"""Runs every diagnoser on every scenario and scores the reports."""

import time
from collections.abc import Callable

from evaluation.case import Case, CaseMaker
from evaluation.diagnosers import Diagnoser
from evaluation.scenario import Scenario
from evaluation.scoring import Score, failed, score
from gpuops.domain.incidents import IncidentReport
from gpuops.llm.metering import TokenLedger


def run(
    diagnosers: list[Diagnoser],
    scenarios: list[Scenario],
    make_case: CaseMaker,
    repeats: int = 1,
    ledger: TokenLedger | None = None,
    on_wrong: Callable[[Case, IncidentReport, Score], None] | None = None,
) -> list[Score]:
    """Each repeat of each scenario gets a fresh case per diagnoser. A diagnoser that raises is scored as failed
    and the run goes on. With `ledger` (the one the LLM is metered on), each score has the tokens it spent.
    `on_wrong` gets every report scored wrong, with its case and score (not the runs that raised)."""
    scores = []
    for repeat in range(repeats):
        for scenario in scenarios:
            for diagnoser in diagnosers:
                case = make_case(scenario)
                before = ledger.remaining() if ledger else 0
                started = time.monotonic()
                try:
                    report = diagnoser.diagnose(case)
                except Exception as e:  # an unreachable LLM, a refused request: the run is wrong, the rest go on
                    scores.append(failed(scenario, diagnoser.name, str(e), repeat, time.monotonic() - started))
                    continue
                spent = before - ledger.remaining() if ledger else 0
                proposed = [p.kind for p in case.proposals]
                seconds = time.monotonic() - started
                scores.append(scored := score(scenario, diagnoser.name, report, proposed, repeat, spent, seconds))
                if on_wrong and not scored.correct:
                    on_wrong(case, report, scored)
    return scores
