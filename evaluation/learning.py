"""Does the LLM help itself? It writes lessons from its mistakes on one half of a scenario set, then the other half
is scored without and with those lessons in the knowledge base.

Lessons are LLM-made, so they live in their own folder and are ingested as kind "lesson", never mixed with the
factual runbooks of evaluation/knowledge/."""

import logging
from collections.abc import Callable
from pathlib import Path

from evaluation.case import Case, CaseMaker, ingest_corpus
from evaluation.diagnosers import Diagnoser, RulesDiagnoser
from evaluation.run import run
from evaluation.scenario import Scenario
from evaluation.scoring import Score
from gpuops.agent.agent import Agent, AgentUnavailable, DraftRefused
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import Correction, IncidentReport
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import TokenLedger

log = logging.getLogger(__name__)

OnWrong = Callable[[Case, IncidentReport, Score], None]  # called by run() for each wrong report
PHASES = ("learned-on", "without-lessons", "with-lessons")  # what Score.split is set to in each phase


def halves(scenarios: list[Scenario]) -> tuple[list[Scenario], list[Scenario]]:
    """The scenarios to learn from (1st, 3rd, ...) and the ones to score (2nd, 4th, ...). Alternating, not first
    half and last half, so both halves get each kind of scenario the set lists in turn, false alarms included."""
    return scenarios[0::2], scenarios[1::2]


def lesson_writer(llm: LlmProvider, limits: AgentLimits, folder: Path, ledger: TokenLedger | None = None) -> OnWrong:
    """For each wrong report of an LLM configuration, the agent writes a lesson from the report and the scenario's
    truth (its label and description), after looking at the case's data again with the read tools. Each is saved
    in `folder` as lesson-NN.md: the model later sees that name, so it names no scenario. The rules baseline is
    skipped: its mistakes aren't the LLM's. A lesson the LLM can't write is logged and skipped."""

    def write(case: Case, report: IncidentReport, score: Score) -> None:
        if score.diagnoser == RulesDiagnoser.name:
            return
        truth = case.scenario.expected_category
        correction = Correction(
            category="unknown" if truth == "insufficient_evidence" else truth, note=case.scenario.description
        )
        try:
            lesson = Agent(llm, case.backend, limits, ledger).learn(report, correction)
        except (AgentUnavailable, DraftRefused):
            log.warning("no lesson from %s on %s", score.diagnoser, score.scenario_id, exc_info=True)
            return
        number = len(list(folder.glob("lesson-*.md"))) + 1
        (folder / f"lesson-{number:02d}.md").write_text(lesson.text(), encoding="utf-8")

    return write


def experiment(
    diagnosers: list[Diagnoser],
    scenarios: list[Scenario],
    make_case: CaseMaker,
    knowledge: KnowledgeBase,
    learn: OnWrong,
    lessons: Path,
    repeats: int = 1,
    ledger: TokenLedger | None = None,
    also_learn_on: list[Scenario] | None = None,
) -> list[Score]:
    """Empties `lessons`, runs `also_learn_on` (scenarios never scored, such as the dev set) and the learning half
    with `learn` writing lessons there, scores the other half, adds
    the lessons to `knowledge` (the one `make_case` uses) and scores that half again. Each score's split is its
    phase, from PHASES."""
    lessons.mkdir(parents=True, exist_ok=True)
    for old in lessons.glob("*.md"):
        old.unlink()
    learn_on, scored_on = halves(scenarios)
    learn_on = [*(also_learn_on or []), *learn_on]

    def phase(name: str, among: list[Scenario], on_wrong: OnWrong | None = None) -> list[Score]:
        done = run(diagnosers, among, make_case, repeats, ledger, on_wrong)
        return [s.model_copy(update={"split": name}) for s in done]

    scores = phase(PHASES[0], learn_on, learn) + phase(PHASES[1], scored_on)
    ingest_corpus(knowledge, lessons, kind="lesson")
    return scores + phase(PHASES[2], scored_on)
