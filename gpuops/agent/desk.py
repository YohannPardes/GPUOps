"""Files what the agent concludes: stored, sent to the administrator, and added to the knowledge base, so later
investigations find similar past incidents with search_knowledge(kind="incident"). When a person corrects a report,
the agent writes a lesson about its mistake, found with search_knowledge(kind="lesson")."""

import logging
from collections.abc import Callable

from gpuops.agent.loop import AgentUnavailable
from gpuops.domain.decisions import Screening
from gpuops.domain.incidents import Correction, IncidentReport, Lesson
from gpuops.domain.jobs import Job
from gpuops.domain.knowledge import DocMetadata
from gpuops.domain.monitoring import Anomaly
from gpuops.domain.notifications import Notification
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.storage.base import IncidentStore

log = logging.getLogger(__name__)


class IncidentDesk:
    def __init__(
        self,
        investigate: Callable[[Anomaly | Job], IncidentReport],
        store: IncidentStore,
        notifier: Notifier,
        knowledge: KnowledgeBase,
        screen: Callable[[Anomaly | Job], Screening] = lambda about: Screening(investigate=True),
        check: Callable[[IncidentReport], IncidentReport] = lambda report: report,
        learn: Callable[[IncidentReport, Correction], Lesson] | None = None,
        already_told: Callable[[str], bool] = lambda incident_id: False,
    ) -> None:
        """investigate: the agent's investigation, which raises AgentUnavailable when the LLM can't be reached.
        screen: whether it is worth investigating (Triage.screen); check: the report's last check (Triage.check).
        learn: the agent writing a lesson about a report a person corrected (Agent.learn).
        already_told: whether the agent wrote to the administrator itself about this incident id."""
        self._already_told = already_told
        self._learn = learn
        self._investigate = investigate
        self._screen = screen
        self._check = check
        self._store = store
        self._notifier = notifier
        self._knowledge = knowledge

    def investigate(self, about: Anomaly | Job) -> IncidentReport | None:
        """Investigate and file the checked report. None when the agent is unavailable: that is logged, nothing is
        filed. None too when screened out: nothing is filed, and a failed job that is no repeat is told as it is."""
        screening = self._screen(about)
        if not screening.investigate:
            log.info("not investigating %s: %s", about, screening.reason)
            if isinstance(about, Job) and screening.duplicate_of is None:  # a repeat was told already
                self._tell(Notification(severity="warning", title=f"Job {about.id} failed", text=screening.reason))
            return None
        try:
            report = self._check(self._investigate(about))
        except AgentUnavailable:
            log.warning("could not investigate %s: the agent is unavailable", about, exc_info=True)
            return None
        self.file(report)
        return report

    def file(self, report: IncidentReport) -> None:
        """Store the report, tell the administrator unless the agent already did, and add it to the knowledge base.
        A notification or an ingest that fails is logged: the report stays stored."""
        self._store.save(report)
        title = f"{report.category} on {report.node_id or 'the fleet'}"
        cause = report.probable_root_cause or "not established: insufficient evidence"
        note = Notification(
            severity=report.severity,
            title=title,
            text=f"Probable cause: {cause}",
            node_id=report.node_id,
            incident_id=report.incident_id,
        )
        if not self._already_told(report.incident_id):
            self._tell(note)
        metadata = DocMetadata(
            doc_id=report.incident_id, kind="incident", source="gpuops", title=title, error_category=report.category
        )
        try:  # the embedder or vector store being down must not lose the incident: it is stored already
            self._knowledge.ingest(_as_text(report, title, cause).encode(), "text/plain", metadata)
        except Exception:
            log.exception("incident %s not added to the knowledge base", report.incident_id)

    def correct(self, incident_id: str, correction: Correction) -> Lesson | None:
        """Have the agent write a lesson about the report a person corrected, and add it to the knowledge base as a
        "lesson", apart from the factual documents. None for an unknown incident. AgentUnavailable or DraftRefused
        from the agent; the report itself is left as it was filed."""
        report = self._store.get(incident_id)
        if report is None or self._learn is None:
            return None
        lesson = self._learn(report, correction)
        metadata = DocMetadata(
            doc_id=f"lesson-{incident_id}",  # one lesson per incident: a new correction replaces it
            kind="lesson",
            source="gpuops-agent",  # written by the LLM, not a factual source
            title=lesson.title,
            error_category=correction.category,
        )
        self._knowledge.ingest(lesson.text().encode(), "text/plain", metadata)
        return lesson

    def _tell(self, note: Notification) -> None:
        try:
            self._notifier.notify(note)
        except NotificationFailed:
            log.exception("notification %r not delivered", note.title)


def _as_text(report: IncidentReport, title: str, cause: str) -> str:
    """The report as plain text for the knowledge base: what was seen, what was thought, what it turned out to be."""
    return "\n\n".join(
        [
            f"Incident {report.incident_id}: {title} ({report.severity})",
            "Symptoms: " + "; ".join(report.symptoms),
            "Hypotheses: " + "; ".join(report.hypotheses),
            f"Probable cause: {cause}",
        ]
    )
