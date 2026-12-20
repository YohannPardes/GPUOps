"""The agent module end to end, through its public interface: the four abilities on a small backend and a FakeLlm.
The model's claims are never trusted: ids, evidence, sources and proposals come from what really happened."""

from datetime import UTC, datetime
from typing import Any, get_args

import pytest
from langchain_core.messages import ToolMessage

from gpuops.agent.agent import Agent, AgentUnavailable, DraftRefused
from gpuops.domain.agent import AgentLimits, Budget
from gpuops.domain.incidents import Correction, IncidentCategory, IncidentReport
from gpuops.domain.monitoring import Anomaly
from gpuops.llm.metering import TokenLedger
from tests.fakes import FakeClock, FakeLlm
from tests.modules.agent_backend import FAILED, NOW, RecordingProposals, make_backend

SMALL = Budget(max_tool_calls=2, timeout_s=30, max_tokens=50_000)
LARGE = Budget(max_tool_calls=6, timeout_s=30, max_tokens=50_000)
LIMITS = AgentLimits(
    incident={"info": SMALL, "warning": SMALL, "critical": LARGE},
    question=SMALL,
    drafting=SMALL,
    daily_tokens=1_000_000,
)
HOT = Anomaly(
    rule_id="gpu-hot",
    node_id="workstation",
    gpu_index=0,
    severity="info",
    started_at=NOW,
    message="GPU 0 above 85 °C for 60 s",
)

REPORT: dict[str, Any] = {
    "incident_id": "chosen-by-the-model",
    "node_id": "workstation",
    "gpu_index": 0,
    "category": "cuda_oom",
    "severity": "critical",
    "symptoms": ["training exited with CUDA out of memory"],
    "hypotheses": ["the job needs more VRAM than is free"],
    "probable_root_cause": "the job needs more VRAM than is free",
    "evidence": [
        {"source": "get_job_logs", "observation": "CUDA out of memory"},
        {"source": "a_tool_never_called", "observation": "made up"},
    ],
    "knowledge_sources": ["rb-dataloader", "a-document-never-retrieved"],
    "confidence": "high",
    "insufficient_evidence": False,
    "action_ids": ["an-action-nobody-filed"],
}
ANSWER: dict[str, Any] = {
    "answer": "Your GPU waits for data: 23% busy while the CPU is at 97%.",
    "evidence": [{"source": "get_fleet_status", "observation": "GPU 23%, CPU 97%"}],
    "knowledge_sources": [],
    "confidence": "medium",
    "insufficient_evidence": False,
    "related_incident_id": "chosen-by-the-model",
}
SLOW_TRAINING = REPORT | {
    "category": "cpu_bottleneck",
    "severity": "warning",
    "evidence": [{"source": "get_fleet_status", "observation": "GPU 23%, CPU 97%"}],
    "knowledge_sources": [],
}
RULE = {
    "name": "hot GPU",
    "conditions": [{"metric": "gpu_temperature_c", "op": ">", "threshold": 85, "for_s": 60}],
    "severity": "warning",
    "action": "notify",
}
LESSON: dict[str, Any] = {
    "title": "A short spike under the thresholds is not a fault",
    "symptoms": ["GPU at 60 C for a minute while a job ran"],
    "telling_evidence": ["no throttle reason was ever reported"],
    "applies_when": ["GPU temperature under 80 C", "throttle_reasons empty for the whole window"],
    "does_not_apply_when": ["any throttle reason is reported"],
    "rule_of_thumb": "without a throttle reason, a warm GPU is not throttling",
}
HEALTHY = Correction(category="unknown", note="nothing was wrong: the GPU was warming up under a normal load")
JOB = {"name": "wav2vec2", "command": ["python", "train.py"], "estimated_vram_gb": 22, "importance": 3}


def make_agent(llm: FakeLlm, ledger: TokenLedger | None = None) -> tuple[Agent, RecordingProposals]:
    proposals = RecordingProposals()
    return Agent(llm, make_backend(proposals, FakeClock(NOW)), LIMITS, ledger), proposals


# --- investigation ---


def test_an_investigation_keeps_only_what_really_happened() -> None:
    llm = FakeLlm(
        answers=[REPORT], script=[("get_job_logs", {"job_id": FAILED.id}), ("search_knowledge", {"query": "x"})]
    )
    agent, _ = make_agent(llm)

    report = agent.investigate(FAILED)

    assert report.incident_id != "chosen-by-the-model"  # the backend assigns ids
    assert report.created_at == NOW
    assert [e.source for e in report.evidence] == ["get_job_logs"]
    assert report.knowledge_sources == ["rb-dataloader"]
    assert report.action_ids == []
    assert report.confidence == "high"  # what's left still supports it


def test_an_investigation_starts_from_the_telemetry_summary_and_the_knowledge_hits() -> None:
    llm = FakeLlm(answers=[REPORT])
    agent, _ = make_agent(llm)

    agent.investigate(HOT)

    told = " ".join(str(m.content) for m in llm.last_prompt)
    assert '"node_id": "workstation"' in told and "raise num_workers" in told


def test_a_report_may_cite_the_briefed_telemetry_and_documents_without_a_tool_call() -> None:
    cited = REPORT | {"evidence": [{"source": "telemetry", "observation": "GPU 23% busy, CPU 97%"}]}
    agent, _ = make_agent(FakeLlm(answers=[cited]))

    report = agent.investigate(HOT)

    assert [e.source for e in report.evidence] == ["telemetry"]
    assert report.knowledge_sources == ["rb-dataloader"]


def test_the_model_is_not_asked_for_what_the_backend_decides() -> None:
    finding = {k: v for k, v in REPORT.items() if k not in {"incident_id", "action_ids", "created_at"}}
    agent, _ = make_agent(FakeLlm(answers=[finding], script=[("get_job_logs", {"job_id": FAILED.id})]))

    report = agent.investigate(FAILED)

    assert report.category == "cuda_oom"
    assert report.insufficient_evidence is False


def test_proposals_filed_during_an_investigation_are_linked_both_ways() -> None:
    llm = FakeLlm(answers=[REPORT], script=[("cancel_job", {"job_id": FAILED.id, "reason": "it keeps failing"})])
    agent, proposals = make_agent(llm)

    report = agent.investigate(FAILED)

    [proposal] = proposals.filed
    assert report.action_ids == [proposal.id]
    assert proposal.incident_id == report.incident_id


def test_each_investigation_gets_its_own_id() -> None:
    agent, _ = make_agent(FakeLlm(answers=[REPORT]))

    assert agent.investigate(FAILED).incident_id != agent.investigate(FAILED).incident_id


@pytest.mark.parametrize(("about", "budget"), [(HOT, SMALL), (FAILED, LARGE)])
def test_an_investigation_that_never_concludes_stays_within_its_budget(about: Anomaly | Any, budget: Budget) -> None:
    llm = FakeLlm(keeps_calling_tools=True)
    agent, _ = make_agent(llm)

    report = agent.investigate(about)

    assert report.insufficient_evidence is True
    assert report.confidence == "low"
    assert llm.calls <= budget.max_tool_calls + 1


def test_an_anomaly_without_a_conclusion_still_gets_a_report_about_it() -> None:
    agent, _ = make_agent(FakeLlm())

    report = agent.investigate(HOT)

    assert (report.node_id, report.gpu_index, report.severity) == ("workstation", 0, "info")
    assert report.insufficient_evidence is True


def test_a_failed_job_without_a_conclusion_still_gets_a_report_about_it() -> None:
    agent, _ = make_agent(FakeLlm())

    report = agent.investigate(FAILED)

    assert report.node_id == "workstation"
    assert report.insufficient_evidence is True


# --- questions ---


def test_a_question_gets_a_grounded_answer_and_no_incident_when_nothing_is_wrong() -> None:
    llm = FakeLlm(answers=[{"answer": ANSWER, "incident": None}], script=[("get_fleet_status", {})])
    agent, _ = make_agent(llm)

    answer, incident = agent.answer("Why is my training slow?", node_id="workstation")

    assert answer.answer == ANSWER["answer"]
    assert answer.insufficient_evidence is False
    assert answer.related_incident_id is None
    assert incident is None


def test_a_question_that_uncovers_a_problem_files_a_linked_incident() -> None:
    llm = FakeLlm(answers=[{"answer": ANSWER, "incident": SLOW_TRAINING}], script=[("get_fleet_status", {})])
    agent, _ = make_agent(llm)

    answer, incident = agent.answer("Why is my training slow?")

    assert incident is not None
    assert incident.incident_id != "chosen-by-the-model"
    assert answer.related_incident_id == incident.incident_id


def test_a_problem_the_evidence_does_not_support_is_not_filed() -> None:
    llm = FakeLlm(answers=[{"answer": ANSWER, "incident": REPORT}], script=[("get_fleet_status", {})])
    agent, _ = make_agent(llm)  # REPORT's only real-looking evidence is from a tool this run never called

    answer, incident = agent.answer("Why is my training slow?")

    assert incident is None
    assert answer.related_incident_id is None


def test_a_question_cannot_file_actions() -> None:
    llm = FakeLlm(
        answers=[{"answer": ANSWER}],
        script=[("cancel_job", {"job_id": FAILED.id, "reason": "asked"}), ("get_fleet_status", {})],
    )
    agent, proposals = make_agent(llm)

    agent.answer("Cancel the failed job")

    assert proposals.filed == []


def test_a_question_the_agent_cannot_settle_says_so() -> None:
    llm = FakeLlm(keeps_calling_tools=True)
    agent, _ = make_agent(llm)

    answer, incident = agent.answer("Why is my training slow?")

    assert answer.insufficient_evidence is True
    assert answer.confidence == "low"
    assert incident is None
    assert llm.calls <= SMALL.max_tool_calls + 1


# --- drafts ---


def test_a_rule_is_drafted_from_plain_language() -> None:
    agent, _ = make_agent(FakeLlm(answers=[RULE]))

    rule = agent.draft_rule("tell me when the GPU is above 85 °C for a minute")

    assert rule.conditions[0].threshold == 85


def test_a_job_is_drafted_from_plain_language() -> None:
    agent, proposals = make_agent(FakeLlm(answers=[JOB]))

    spec = agent.draft_job("run wav2vec2 tonight, about 22 GB, importance 3")

    assert (spec.estimated_vram_gb, spec.importance) == (22, 3)
    assert proposals.filed == []  # a draft is only a draft


def test_a_draft_never_waits_past_the_drafting_budget() -> None:
    llm = FakeLlm(answers=[RULE])
    agent, _ = make_agent(llm)

    agent.draft_rule("tell me when the GPU is above 85 °C for a minute")

    assert llm.timeouts and all(t is not None and t <= SMALL.timeout_s for t in llm.timeouts)


@pytest.mark.parametrize(
    ("draft", "answer"),
    [("draft_rule", RULE | {"conditions": []}), ("draft_job", JOB | {"estimated_vram_gb": -5, "importance": 9})],
)
def test_a_draft_that_does_not_validate_is_refused(draft: str, answer: dict[str, Any]) -> None:
    agent, _ = make_agent(FakeLlm(answers=[answer]))

    with pytest.raises(DraftRefused):
        getattr(agent, draft)("anything")


def test_a_draft_the_model_cannot_give_is_refused() -> None:
    agent, _ = make_agent(FakeLlm(answers=[]))

    with pytest.raises(DraftRefused):
        agent.draft_rule("anything")


# --- lessons ---


def wrong_report() -> IncidentReport:
    return IncidentReport.model_validate(REPORT | {"category": "thermal_throttling", "incident_id": "INC-1"})


def test_a_lesson_is_written_about_a_corrected_report() -> None:
    llm = FakeLlm(answers=[LESSON])
    agent, proposals = make_agent(llm)

    lesson = agent.learn(wrong_report(), HEALTHY)

    assert lesson.rule_of_thumb == LESSON["rule_of_thumb"]
    said = " ".join(str(m.content) for m in llm.last_prompt)
    assert HEALTHY.note in said and "thermal_throttling" in said  # the model sees what it said and what was true
    assert proposals.filed == []  # writing a lesson acts on nothing


def test_a_lesson_is_written_after_looking_at_the_real_data() -> None:
    llm = FakeLlm(answers=[LESSON], script=[("get_fleet_status", {})])
    agent, _ = make_agent(llm)

    agent.learn(wrong_report(), HEALTHY)

    assert any(isinstance(m, ToolMessage) for m in llm.last_prompt)  # the model saw what a read tool returned


def test_writing_a_lesson_can_only_read() -> None:
    stop = ("stop_node", {"node_id": "workstation", "reason": "r"})
    agent, proposals = make_agent(FakeLlm(answers=[LESSON], script=[stop]))

    agent.learn(wrong_report(), HEALTHY)

    assert proposals.filed == []


def test_a_lesson_that_never_concludes_stays_within_the_drafting_budget() -> None:
    llm = FakeLlm(answers=[LESSON], keeps_calling_tools=True)
    agent, _ = make_agent(llm)

    agent.learn(wrong_report(), HEALTHY)

    assert llm.calls <= SMALL.max_tool_calls + 1


def test_a_lesson_without_checkable_conditions_is_refused() -> None:
    agent, _ = make_agent(FakeLlm(answers=[LESSON | {"applies_when": []}]))

    with pytest.raises(DraftRefused):
        agent.learn(wrong_report(), HEALTHY)


def test_what_was_concluded_and_what_was_true_come_from_the_report_and_the_correction() -> None:
    swapped = LESSON | {"concluded": "a healthy GPU", "actually": "thermal throttling"}  # the model mixes them up
    lesson = make_agent(FakeLlm(answers=[swapped]))[0].learn(wrong_report(), HEALTHY)

    assert "thermal_throttling" in lesson.concluded and HEALTHY.note not in lesson.concluded
    assert HEALTHY.note in lesson.actually and "unknown" in lesson.actually


@pytest.mark.parametrize("title", ["Conclusion", "Lesson", "lesson learned", ""])
def test_a_lesson_without_a_real_title_is_refused(title: str) -> None:
    agent, _ = make_agent(FakeLlm(answers=[LESSON | {"title": title}]))

    with pytest.raises(DraftRefused):
        agent.learn(wrong_report(), HEALTHY)


@pytest.mark.parametrize(
    "field", ["title", "symptoms", "telling_evidence", "applies_when", "does_not_apply_when", "rule_of_thumb"]
)
@pytest.mark.parametrize("word", ["workstation", "Hidden"])  # a node of the backend's fleet, a guess
def test_a_lesson_that_names_a_machine_or_guesses_at_hidden_things_is_refused(field: str, word: str) -> None:
    value = LESSON[field]
    bad = f"{value} on {word}" if isinstance(value, str) else [*value, f"seen on {word}"]
    agent, _ = make_agent(FakeLlm(answers=[LESSON | {field: bad}]))

    with pytest.raises(DraftRefused):
        agent.learn(wrong_report(), HEALTHY)


def test_a_lesson_the_model_cannot_give_is_refused() -> None:
    agent, _ = make_agent(FakeLlm(answers=[]))

    with pytest.raises(DraftRefused):
        agent.learn(wrong_report(), HEALTHY)


def test_past_the_daily_cap_no_lesson_is_written() -> None:
    llm = FakeLlm(answers=[LESSON])
    agent, _ = make_agent(llm, spent_ledger())

    with pytest.raises(AgentUnavailable):
        agent.learn(wrong_report(), HEALTHY)
    assert llm.calls == 0


def test_a_lesson_reads_as_text_with_its_title_first() -> None:
    text = make_agent(FakeLlm(answers=[LESSON]))[0].learn(wrong_report(), HEALTHY).text()

    assert text.splitlines()[0].endswith(LESSON["title"])
    parts = [HEALTHY.note, LESSON["rule_of_thumb"], *LESSON["telling_evidence"], *LESSON["applies_when"]]
    assert all(part in text for part in [*parts, *LESSON["does_not_apply_when"]])


# --- an unreachable LLM ---


@pytest.mark.parametrize(
    "ability",
    [
        lambda a: a.investigate(FAILED),
        lambda a: a.answer("Why is my training slow?"),
        lambda a: a.draft_rule("anything"),
        lambda a: a.draft_job("anything"),
        lambda a: a.learn(wrong_report(), HEALTHY),
    ],
    ids=["investigate", "answer", "draft_rule", "draft_job", "learn"],
)
def test_an_unreachable_llm_makes_the_agent_unavailable(ability: Any) -> None:
    agent, _ = make_agent(FakeLlm(answers=[REPORT, RULE, JOB, LESSON], down=True))

    with pytest.raises(AgentUnavailable):
        ability(agent)


# --- the daily cap ---


def spent_ledger() -> TokenLedger:
    ledger = TokenLedger(100, FakeClock(datetime(2026, 12, 14, 12, 0, tzinfo=UTC)))
    ledger.spend(100)
    return ledger


def test_past_the_daily_cap_investigations_and_questions_do_not_call_the_llm() -> None:
    llm = FakeLlm(answers=[REPORT])
    agent, _ = make_agent(llm, spent_ledger())

    report = agent.investigate(FAILED)
    answer, _ = agent.answer("Why is my training slow?")

    assert report.insufficient_evidence is True
    assert answer.insufficient_evidence is True
    assert llm.calls == 0


@pytest.mark.parametrize("draft", ["draft_rule", "draft_job"])
def test_past_the_daily_cap_drafts_are_unavailable(draft: str) -> None:
    llm = FakeLlm(answers=[RULE, JOB])
    agent, _ = make_agent(llm, spent_ledger())

    with pytest.raises(AgentUnavailable):
        getattr(agent, draft)("anything")
    assert llm.calls == 0


# --- what a report says ---


def test_a_report_s_category_is_always_one_of_the_incident_categories() -> None:
    free_text = REPORT | {"category": "GPU memory exhaustion"}
    agent, _ = make_agent(FakeLlm(answers=[free_text], script=[("get_job_logs", {"job_id": FAILED.id})]))

    assert agent.investigate(FAILED).category in get_args(IncidentCategory)


def test_a_model_offered_the_categories_can_name_one() -> None:
    evidence = [{"source": "get_fleet_status", "observation": "91 C"}]
    hot = REPORT | {"category": "thermal_throttling", "evidence": evidence}
    agent, _ = make_agent(FakeLlm(answers=[hot], script=[("get_fleet_status", {})]))

    assert agent.investigate(HOT).category == "thermal_throttling"


@pytest.mark.parametrize("about", [HOT, FAILED])
def test_a_report_the_model_left_unplaced_is_where_its_trigger_happened(about: Anomaly | Any) -> None:
    unplaced = REPORT | {"node_id": None, "gpu_index": None}
    agent, _ = make_agent(FakeLlm(answers=[unplaced], script=[("get_job_logs", {"job_id": FAILED.id})]))

    report = agent.investigate(about)

    assert (report.node_id, report.gpu_index) == ("workstation", 0)


def test_a_report_the_model_placed_keeps_its_place() -> None:
    elsewhere = REPORT | {"node_id": "lab-server", "gpu_index": 1}
    agent, _ = make_agent(FakeLlm(answers=[elsewhere], script=[("get_job_logs", {"job_id": FAILED.id})]))

    report = agent.investigate(HOT)

    assert (report.node_id, report.gpu_index) == ("lab-server", 1)


@pytest.mark.parametrize("about", [HOT, FAILED])
def test_what_the_agent_was_given_about_its_trigger_can_be_cited(about: Anomaly | Any) -> None:
    from_the_trigger = REPORT | {"evidence": [{"source": "trigger", "observation": "what the backend reported"}]}
    agent, _ = make_agent(FakeLlm(answers=[from_the_trigger]))

    report = agent.investigate(about)

    assert [e.source for e in report.evidence] == ["trigger"]
    assert report.insufficient_evidence is False
