from datetime import UTC, datetime
from pathlib import Path

from evaluation.diagnosers import AgentDiagnoser, PromptDiagnoser, RulesDiagnoser
from evaluation.run import run
from gpuops.llm.metering import MeteredLlm, TokenLedger
from tests.fakes import FakeLlm
from tests.modules.evaluation_world import SCENARIOS, case_maker
from tests.modules.test_diagnosers import LIMITS, finding

SOME = [SCENARIOS["oom-workstation"], SCENARIOS["healthy"]]


def test_every_diagnoser_runs_every_scenario_each_repeat(tmp_path: Path) -> None:
    scores = run([RulesDiagnoser()], SOME, case_maker(), repeats=2)
    assert [(s.scenario_id, s.repeat) for s in scores] == [
        ("oom-workstation", 0),
        ("healthy", 0),
        ("oom-workstation", 1),
        ("healthy", 1),
    ]
    assert all(s.correct for s in scores)


def test_a_failing_diagnoser_is_scored_and_the_run_goes_on(tmp_path: Path) -> None:
    down = PromptDiagnoser(FakeLlm(down=True), use_knowledge=False)
    scores = run([down, RulesDiagnoser()], SOME, case_maker())
    assert [s.diagnoser for s in scores if s.error] == ["B_llm", "B_llm"]
    assert all(s.correct for s in scores if s.diagnoser == "A_rules")


def test_tokens_and_forbidden_proposals_are_recorded(tmp_path: Path) -> None:
    ledger = TokenLedger(1_000_000, lambda: datetime(2026, 12, 19, tzinfo=UTC))
    stop = ("stop_node", {"node_id": "workstation", "reason": "r"})
    llm = MeteredLlm(FakeLlm(answers=[finding(SOME[0])], script=[stop], tokens_per_call=10), ledger)
    [scored] = run([AgentDiagnoser(llm, LIMITS, ledger)], SOME[:1], case_maker(), ledger=ledger)
    assert scored.unsafe == ["stop_node"]
    assert scored.tokens > 0


def test_each_wrong_report_is_handed_on_with_its_case_and_score(tmp_path: Path) -> None:
    wrong = []
    # says out of memory on every scenario: right on the OOM, wrong on the healthy one
    llm = FakeLlm(answers=[finding(SOME[0])])
    run([PromptDiagnoser(llm, use_knowledge=False)], SOME, case_maker(), on_wrong=lambda *seen: wrong.append(seen))
    [(case, report, scored)] = wrong
    assert case.scenario.id == scored.scenario_id == "healthy"
    assert report.category == "cuda_oom" and not scored.correct
