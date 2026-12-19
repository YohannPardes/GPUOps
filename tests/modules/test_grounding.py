"""The backend's check of the model's claims against what really happened in the run."""

from typing import Any

from gpuops.agent.grounding import ground
from gpuops.agent.loop import Trace
from gpuops.domain.incidents import Answer, Evidence, IncidentReport


def evidence(*sources: str) -> list[Evidence]:
    return [Evidence(source=s, observation=f"seen in {s}") for s in sources]


def report(**overrides: Any) -> IncidentReport:
    fields: dict[str, Any] = {
        "incident_id": "INC-1",
        "category": "cuda_oom",
        "severity": "critical",
        "symptoms": ["out of memory"],
        "hypotheses": ["two jobs on one GPU"],
        "probable_root_cause": "two jobs on one GPU",
        "evidence": evidence("get_job_logs"),
        "knowledge_sources": [],
        "confidence": "high",
        "insufficient_evidence": False,
    }
    return IncidentReport.model_validate(fields | overrides)


def answer(**overrides: Any) -> Answer:
    fields: dict[str, Any] = {
        "answer": "It's fine.",
        "evidence": evidence("get_fleet_status"),
        "knowledge_sources": [],
        "confidence": "medium",
        "insufficient_evidence": False,
    }
    return Answer.model_validate(fields | overrides)


def test_evidence_only_from_tools_that_ran_or_documents_that_were_retrieved() -> None:
    trace = Trace(tools_called={"get_job_logs"}, docs_retrieved={"runbook-oom"})

    grounded = ground(report(evidence=evidence("get_job_logs", "runbook-oom", "made_up_tool")), trace)

    assert [e.source for e in grounded.evidence] == ["get_job_logs", "runbook-oom"]


def test_knowledge_sources_only_from_retrieved_documents() -> None:
    trace = Trace(tools_called={"get_job_logs"}, docs_retrieved={"runbook-oom"})

    grounded = ground(report(knowledge_sources=["runbook-oom", "runbook-made-up"]), trace)

    assert grounded.knowledge_sources == ["runbook-oom"]


def test_action_ids_are_the_proposals_really_filed() -> None:
    trace = Trace(tools_called={"get_job_logs"}, actions_filed=["a-1"])

    grounded = ground(report(action_ids=["a-made-up"]), trace)

    assert grounded.action_ids == ["a-1"]


def test_a_supported_conclusion_keeps_its_confidence() -> None:
    grounded = ground(answer(), Trace(tools_called={"get_fleet_status"}))

    assert grounded.confidence == "medium"
    assert grounded.insufficient_evidence is False


def test_a_conclusion_left_without_evidence_is_insufficient() -> None:
    grounded = ground(answer(), Trace())

    assert grounded.insufficient_evidence is True
    assert grounded.confidence == "low"


def test_a_run_cut_short_keeps_a_supported_conclusion_at_low_confidence() -> None:
    grounded = ground(report(), Trace(tools_called={"get_job_logs"}, exhausted=True))

    assert grounded.insufficient_evidence is False
    assert grounded.confidence == "low"


def test_a_run_cut_short_without_evidence_is_insufficient() -> None:
    grounded = ground(report(), Trace(exhausted=True))

    assert grounded.insufficient_evidence is True


def test_the_model_may_say_itself_that_evidence_is_insufficient() -> None:
    grounded = ground(answer(insufficient_evidence=True), Trace(tools_called={"get_fleet_status"}))

    assert grounded.insufficient_evidence is True
    assert grounded.confidence == "low"


def test_the_rest_of_the_conclusion_is_unchanged() -> None:
    original = report()

    grounded = ground(original, Trace(tools_called={"get_job_logs"}))

    assert grounded == original
