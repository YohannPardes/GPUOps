"""The learning experiment: lessons written from one half of a set, the other half scored without and with them."""

from pathlib import Path
from typing import Any

from evaluation.case import case_maker as make_cases
from evaluation.diagnosers import PromptDiagnoser, RulesDiagnoser
from evaluation.learning import PHASES, experiment, halves, lesson_writer
from evaluation.run import run
from evaluation.scenario import load_scenarios
from tests.fakes import FakeLlm
from tests.modules.evaluation_world import FLEET, ROOT, SCENARIOS, case_maker, corpus
from tests.modules.test_diagnosers import LIMITS, finding

TEST_SET = load_scenarios(ROOT / "scenarios-test.yaml")
SOME = [SCENARIOS["oom-workstation"], SCENARIOS["healthy"]]
LESSON: dict[str, Any] = {
    "title": "Normal readings are not a fault",
    "symptoms": ["every reading in range"],
    "concluded": "CUDA out of memory",
    "actually": "a healthy machine",
    "telling_evidence": ["VRAM well under the total", "no failed job"],
    "applies_when": ["VRAM used under 80% of total", "no failed job"],
    "does_not_apply_when": ["a job failed with CUDA out of memory"],
    "rule_of_thumb": "with every reading in range and no failed job, say insufficient evidence",
}


def always_oom() -> FakeLlm:
    """Calls everything out of memory, and writes the lesson when asked."""
    return FakeLlm(answers=[finding(SOME[0]), LESSON])


def test_the_halves_alternate_and_never_share_a_scenario() -> None:
    learn, scored = halves(TEST_SET)
    assert [s.id for s in learn] == [s.id for s in TEST_SET[0::2]]
    assert [s.id for s in scored] == [s.id for s in TEST_SET[1::2]]
    # both halves hold false alarms, so a lesson about them can be written and then tested
    assert all(any(s.expected_category == "insufficient_evidence" for s in half) for half in (learn, scored))


def test_a_lesson_is_written_for_each_wrong_llm_report(tmp_path: Path) -> None:
    llm = always_oom()
    write = lesson_writer(llm, LIMITS, tmp_path)
    run([PromptDiagnoser(llm, use_knowledge=False), RulesDiagnoser()], SOME, case_maker(), on_wrong=write)

    [lesson] = tmp_path.glob("*.md")
    assert lesson.name == "lesson-01.md"  # the model sees the doc id: it names no scenario
    assert lesson.read_text(encoding="utf-8").splitlines()[0].endswith(LESSON["title"])


def test_the_rules_baseline_writes_no_lessons(tmp_path: Path) -> None:
    write = lesson_writer(always_oom(), LIMITS, tmp_path)
    run([RulesDiagnoser()], [SCENARIOS["memory-leak"]], case_maker(), on_wrong=write)  # A misses leaks

    assert list(tmp_path.glob("*.md")) == []


def test_a_lesson_the_llm_cannot_write_is_skipped(tmp_path: Path) -> None:
    write = lesson_writer(FakeLlm(answers=[]), LIMITS, tmp_path)
    run([PromptDiagnoser(always_oom(), use_knowledge=False)], SOME, case_maker(), on_wrong=write)

    assert list(tmp_path.glob("*.md")) == []


def test_the_scored_half_runs_without_then_with_the_lessons(tmp_path: Path) -> None:
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "stale.md").write_text("Lesson: from an earlier run\n")
    knowledge = corpus()
    make_case = make_cases(FLEET, knowledge, tmp_path / "cases")
    llm = always_oom()
    scenarios = [SCENARIOS["healthy"], SCENARIOS["healthy-idle-server"], SCENARIOS["oom-workstation"]]

    scores = experiment(
        [PromptDiagnoser(llm, use_knowledge=True)],
        scenarios,
        make_case,
        knowledge,
        lesson_writer(llm, LIMITS, lessons),
        lessons,
    )

    assert [(s.split, s.scenario_id) for s in scores] == [
        (PHASES[0], "healthy"),
        (PHASES[0], "oom-workstation"),
        (PHASES[1], "healthy-idle-server"),
        (PHASES[2], "healthy-idle-server"),
    ]
    assert [p.name for p in lessons.glob("*.md")] == ["lesson-01.md"]  # the stale one is gone
    [hit] = knowledge.search("healthy machine", filters={"kind": "lesson"})
    assert hit.chunk.metadata.doc_id == "lesson-01"


def test_lessons_can_also_come_from_other_scenarios_never_scored(tmp_path: Path) -> None:
    knowledge = corpus()
    lessons = tmp_path / "lessons"
    llm = always_oom()
    scenarios = [SCENARIOS["oom-workstation"], SCENARIOS["healthy-idle-server"]]

    scores = experiment(
        [PromptDiagnoser(llm, use_knowledge=True)],
        scenarios,
        make_cases(FLEET, knowledge, tmp_path / "cases"),
        knowledge,
        lesson_writer(llm, LIMITS, lessons),
        lessons,
        also_learn_on=[SCENARIOS["healthy"]],
    )

    assert [(s.split, s.scenario_id) for s in scores] == [
        (PHASES[0], "healthy"),
        (PHASES[0], "oom-workstation"),
        (PHASES[1], "healthy-idle-server"),
        (PHASES[2], "healthy-idle-server"),
    ]
    assert len(list(lessons.glob("*.md"))) == 1
