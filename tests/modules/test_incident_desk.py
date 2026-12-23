"""The IncidentDesk contract: what the agent concludes is stored, told, and remembered for later searches."""

from datetime import UTC, datetime

import pytest

from gpuops.agent.desk import IncidentDesk
from gpuops.agent.loop import AgentUnavailable
from gpuops.domain.decisions import Screening
from gpuops.domain.incidents import Correction, IncidentReport, Lesson
from gpuops.domain.jobs import Job, JobSpec
from gpuops.domain.monitoring import Anomaly
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import FailingNotifier, HashEmbedder, InMemoryIncidentStore, RecordingNotifier

NOW = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
FAILED = Job(
    id="job-1",
    spec=JobSpec(name="training", command=["python", "train.py"], estimated_vram_gb=18),
    status="failed",
    submitted_at=NOW,
)
REPORT = IncidentReport(
    incident_id="INC-1",
    node_id="workstation",
    category="cuda_oom",
    severity="critical",
    symptoms=["training exited with CUDA out of memory"],
    hypotheses=["two jobs shared the GPU"],
    probable_root_cause="training and embeddings needed more VRAM than the GPU has",
    evidence=[],
    knowledge_sources=[],
    confidence="low",
    insufficient_evidence=True,
    created_at=NOW,
)


LESSON = Lesson(
    title="Two jobs on one GPU: check what each one holds",
    symptoms=["training exited with CUDA out of memory"],
    concluded="the GPU is too small for the training job",
    actually="an embeddings job held half the VRAM",
    telling_evidence=["the GPU history showed VRAM in use before training started"],
    applies_when=["VRAM used above 40% of total before the job started"],
    does_not_apply_when=["the GPU was empty when the job started"],
    rule_of_thumb="before blaming the job's size, look at what else holds VRAM on that GPU",
)
CORRECTION = Correction(category="cuda_oom", note="the embeddings job held the memory, not training")


def knowledge() -> KnowledgeBase:
    return KnowledgeBase(TextConverter(), Chunker(max_length=500), HashEmbedder(), InMemoryVectorStore(), top_k=3)


def unavailable(about: Anomaly | Job) -> IncidentReport:
    raise AgentUnavailable("the LLM is down")


def test_an_investigation_is_stored_told_and_searchable() -> None:
    store, notifier, kb = InMemoryIncidentStore(), RecordingNotifier(), knowledge()
    desk = IncidentDesk(lambda about: REPORT, store, notifier, kb)

    assert desk.investigate(FAILED) == REPORT

    assert store.list() == [REPORT]
    [told] = notifier.sent
    assert (told.incident_id, told.node_id, told.severity) == ("INC-1", "workstation", "critical")
    [hit] = kb.search("CUDA out of memory", filters={"kind": "incident"})
    assert hit.chunk.metadata.doc_id == "INC-1"


def test_a_report_the_agent_already_wrote_to_the_administrator_about_is_not_told_again() -> None:
    store, notifier, kb = InMemoryIncidentStore(), RecordingNotifier(), knowledge()
    desk = IncidentDesk(
        lambda about: REPORT, store, notifier, kb, already_told=lambda incident_id: incident_id == "INC-1"
    )

    desk.investigate(FAILED)

    assert notifier.sent == []
    assert store.list() == [REPORT]  # still filed
    assert kb.search("CUDA out of memory", filters={"kind": "incident"})


def test_an_unavailable_agent_files_nothing() -> None:
    store, notifier = InMemoryIncidentStore(), RecordingNotifier()
    desk = IncidentDesk(unavailable, store, notifier, knowledge())

    assert desk.investigate(FAILED) is None
    assert store.list() == []
    assert notifier.sent == []


def test_a_report_stays_filed_when_the_notification_fails() -> None:
    store, kb = InMemoryIncidentStore(), knowledge()
    desk = IncidentDesk(lambda about: REPORT, store, FailingNotifier(), kb)

    desk.file(REPORT)

    assert store.get("INC-1") == REPORT
    assert kb.search("CUDA out of memory", filters={"kind": "incident"})


@pytest.mark.parametrize("times", [1, 2])
def test_filing_the_same_report_again_keeps_one_copy(times: int) -> None:
    store, kb = InMemoryIncidentStore(), knowledge()
    desk = IncidentDesk(lambda about: REPORT, store, RecordingNotifier(), kb)
    for _ in range(times):
        desk.file(REPORT)

    assert store.list() == [REPORT]
    assert {h.chunk.metadata.doc_id for h in kb.search("CUDA out of memory", k=10)} == {"INC-1"}


# --- screening and the last check ---


def test_a_screened_out_repeat_is_neither_investigated_nor_filed() -> None:
    store, notifier = InMemoryIncidentStore(), RecordingNotifier()
    repeat = Screening(investigate=False, reason="a repeat of INC-0", duplicate_of="INC-0")
    desk = IncidentDesk(unavailable, store, notifier, knowledge(), lambda about: repeat)

    assert desk.investigate(FAILED) is None  # and the agent wasn't asked: unavailable would have logged it
    assert (store.list(), notifier.sent) == ([], [])


def test_a_job_screened_out_on_its_own_bug_is_still_told() -> None:
    store, notifier = InMemoryIncidentStore(), RecordingNotifier()
    bug = Screening(investigate=False, reason="a bug or bad input in the job's own code", failure="job_bug")
    desk = IncidentDesk(lambda about: REPORT, store, notifier, knowledge(), lambda a: bug)

    assert desk.investigate(FAILED) is None
    assert store.list() == []
    [told] = notifier.sent
    assert "job-1" in told.title + told.text and bug.reason in told.text


def test_the_checked_report_is_the_one_filed() -> None:
    store = InMemoryIncidentStore()
    doubted = REPORT.model_copy(update={"probable_root_cause": None})
    desk = IncidentDesk(lambda about: REPORT, store, RecordingNotifier(), knowledge(), check=lambda r: doubted)

    assert desk.investigate(FAILED) == doubted
    assert store.list() == [doubted]


# --- corrections ---


def test_a_corrected_report_becomes_a_lesson_kept_apart_from_the_facts() -> None:
    store, kb = InMemoryIncidentStore(), knowledge()
    asked = []

    def learn(report: IncidentReport, correction: Correction) -> Lesson:
        asked.append((report, correction))
        return LESSON

    desk = IncidentDesk(lambda about: REPORT, store, RecordingNotifier(), kb, learn=learn)
    desk.file(REPORT)

    assert desk.correct("INC-1", CORRECTION) == LESSON

    assert asked == [(REPORT, CORRECTION)]
    hits = kb.search("embeddings job VRAM", k=10, filters={"kind": "lesson"})
    assert {h.chunk.metadata.doc_id for h in hits} == {"lesson-INC-1"}
    assert LESSON.rule_of_thumb in " ".join(h.chunk.text for h in hits)
    assert store.get("INC-1") == REPORT  # the report stays as it was filed


def test_correcting_an_unknown_incident_writes_no_lesson() -> None:
    kb = knowledge()
    desk = IncidentDesk(
        lambda about: REPORT, InMemoryIncidentStore(), RecordingNotifier(), kb, learn=lambda r, c: LESSON
    )

    assert desk.correct("INC-404", CORRECTION) is None
    assert kb.search("embeddings job VRAM", filters={"kind": "lesson"}) == []


def test_correcting_the_same_incident_again_keeps_one_lesson() -> None:
    kb = knowledge()
    desk = IncidentDesk(
        lambda about: REPORT, InMemoryIncidentStore(), RecordingNotifier(), kb, learn=lambda r, c: LESSON
    )
    desk.file(REPORT)

    desk.correct("INC-1", CORRECTION)
    desk.correct("INC-1", CORRECTION)

    assert len({h.chunk.metadata.doc_id for h in kb.search("VRAM", k=10, filters={"kind": "lesson"})}) == 1
