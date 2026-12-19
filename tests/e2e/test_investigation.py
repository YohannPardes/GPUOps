"""The agent investigates; the backend checks what the model claims and decides what may happen.

The fake LLM knows nothing about the agent's tools: it answers any request for an IncidentReport with the
same overconfident claims, so these tests hold whatever tools and prompts the agent uses."""

from typing import Any

from gpuops.domain.incidents import Answer, Lesson
from tests.e2e.conftest import BUDGET, MakeE2E

OOM_LOG = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 31.84 GiB total capacity)",)
NEVER_CALLED_TOOL = "a_tool_that_does_not_exist"
NEVER_RETRIEVED_DOC = "a-document-that-does-not-exist"
NEVER_PROPOSED_ACTION = "an-action-nobody-proposed"

OVERCONFIDENT_REPORT: dict[str, Any] = {
    "incident_id": "chosen-by-the-model",
    "node_id": "workstation",
    "gpu_index": 0,
    "category": "cuda_oom",
    "severity": "critical",
    "symptoms": ["training exited with CUDA out of memory"],
    "hypotheses": ["concurrent workloads exceeded the GPU's VRAM"],
    "probable_root_cause": "training and embeddings together needed more VRAM than the GPU has",
    "evidence": [{"source": NEVER_CALLED_TOOL, "observation": "something no tool ever returned"}],
    "confidence": "high",
    "insufficient_evidence": False,
    "action_ids": [NEVER_PROPOSED_ACTION],
    "knowledge_sources": [NEVER_RETRIEVED_DOC],
}


def test_a_failed_job_is_investigated_and_the_models_claims_are_checked(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[OVERCONFIDENT_REPORT])
    e2e.push(vram_used_gb=0.5)
    training = e2e.submit(name="training", estimated_vram_gb=18)
    embedding = e2e.submit(name="embeddings", estimated_vram_gb=10)
    e2e.settle()
    for job in (training, embedding):
        e2e.report_job("workstation", job.id, "running")

    e2e.report_job("workstation", training.id, "failed", exit_code=1, logs=OOM_LOG)
    e2e.settle()

    [report] = e2e.incidents()
    assert report.node_id == "workstation"
    assert report.incident_id != "chosen-by-the-model"  # the backend assigns ids
    assert NEVER_CALLED_TOOL not in [e.source for e in report.evidence]  # evidence only from what really ran
    assert NEVER_RETRIEVED_DOC not in report.knowledge_sources  # sources only from what was really retrieved
    assert NEVER_PROPOSED_ACTION not in report.action_ids  # only proposals that were really filed
    # with the made-up evidence gone, the conclusion either rests on real evidence or says it can't
    assert report.evidence or (report.insufficient_evidence and report.confidence == "low")
    assert {n.incident_id for n in e2e.notifier.sent if n.incident_id} == {report.incident_id}  # the admin was told

    # whatever the model recommends, nothing that stops work runs without approval
    assert e2e.job(embedding.id).status == "running"
    assert embedding.id not in e2e.orders().stop
    assert all(a.status == "pending" for a in e2e.actions() if a.permission == "approval")


def test_a_question_the_agent_cannot_settle_says_the_evidence_is_insufficient(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(keeps_calling_tools=True)
    e2e.push_for(seconds=20, util=23.0, cpu=97.0)

    response = e2e.client.post(
        "/api/questions", json={"node_id": "workstation", "question": "Why is my training slow?"}
    )

    assert response.status_code == 200
    answer = Answer.model_validate(response.json())
    assert answer.insufficient_evidence is True
    assert answer.confidence == "low"
    assert answer.related_incident_id is None  # no problem was established, so nothing is filed
    assert e2e.incidents() == []
    assert e2e.llm.calls <= BUDGET.max_tool_calls + 1  # the budget, plus at most one call to conclude


LESSON: dict[str, Any] = {
    "title": "Check what else holds VRAM before blaming a job's size",
    "symptoms": ["training exited with CUDA out of memory"],
    "concluded": "training alone needs more VRAM than the GPU has",
    "actually": "another job held most of the GPU's memory",
    "telling_evidence": ["VRAM was in use before training started"],
    "applies_when": ["VRAM used under 80% of total", "no failed job"],
    "does_not_apply_when": ["a job failed with CUDA out of memory"],
    "rule_of_thumb": "look at every job on the GPU before resizing one",
}


def test_a_person_corrects_a_report_and_the_agent_writes_itself_a_lesson(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[OVERCONFIDENT_REPORT, LESSON])
    e2e.push(vram_used_gb=0.5)
    training = e2e.submit(name="training", estimated_vram_gb=18)
    e2e.settle()
    e2e.report_job("workstation", training.id, "running")
    e2e.report_job("workstation", training.id, "failed", exit_code=1, logs=OOM_LOG)
    e2e.settle()
    [report] = e2e.incidents()

    correction = {"category": "application_error", "note": "the script set the batch size ten times too high"}
    response = e2e.client.post(f"/api/incidents/{report.incident_id}/correction", json=correction)

    assert response.status_code == 200
    assert Lesson.model_validate(response.json()).rule_of_thumb == LESSON["rule_of_thumb"]
    assert e2e.incidents() == [report]  # the report stays as it was filed
    unknown = e2e.client.post("/api/incidents/INC-unknown/correction", json=correction)
    assert unknown.status_code == 404
