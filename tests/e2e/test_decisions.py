"""Small decisions around investigations, answered here by a scripted answerer that is sure of itself: what it
decides changes what the system does, and an answerer that is down changes nothing (the other system tests)."""

from tests.e2e.conftest import MakeE2E
from tests.fakes import ScriptedDecisions

BUG_LOG = ("KeyError: 'labels'",)


def test_a_job_that_clearly_failed_on_its_own_bug_is_told_without_an_investigation(make_e2e: MakeE2E) -> None:
    sure = ScriptedDecisions(choose="bug", confidence=0.95)
    e2e = make_e2e(answerers={"jev": sure, "llm": sure, "ollama": sure})
    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="training", estimated_vram_gb=18)
    e2e.settle()
    e2e.report_job("workstation", job.id, "running")

    e2e.report_job("workstation", job.id, "failed", exit_code=1, logs=BUG_LOG)
    e2e.settle()

    assert e2e.incidents() == []
    assert any(job.id in n.title + n.text for n in e2e.notifier.sent)
