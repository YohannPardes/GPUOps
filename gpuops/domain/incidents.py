"""What the agent concludes: an IncidentReport for a problem, an Answer for a question. Both are grounded:
the backend keeps only evidence and sources that really came from the tools and the knowledge base."""

from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator

from gpuops.domain.monitoring import Severity

Confidence = Literal["low", "medium", "high"]  # an assessment, not a calibrated probability
# What kind of problem a report is about. A fixed list, so reports can be counted, compared and searched by kind.
IncidentCategory = Literal[
    "cuda_oom",
    "memory_leak",
    "thermal_throttling",
    "power_throttling",
    "cpu_bottleneck",
    "node_offline",
    "hardware_error",
    "application_error",
    "other",
    "unknown",
]
# What each category means, for the prompts: a model only sees the names through the output schema, if at all.
CATEGORY_MEANINGS: dict[IncidentCategory, str] = {
    "cuda_oom": "a job asked for more GPU memory than was free and failed or stalled (CUDA out of memory)",
    "memory_leak": "GPU memory use keeps growing over time while the work stays the same",
    "thermal_throttling": "the GPU slows down because it is too hot",
    "power_throttling": "the GPU slows down because it reached its power limit, while it is not too hot",
    "cpu_bottleneck": "the GPU waits for data: the CPU or the input pipeline is saturated",
    "node_offline": "the node stopped reporting",
    "hardware_error": "a GPU fault: Xid or ECC errors, or a GPU that fell off the bus",
    "application_error": "a bug in the job's own code or configuration",
    "other": "an established cause that fits none of the above",
    "unknown": "no cause is established",
}
CATEGORY_HELP = "The kind of problem. unknown when the facts don't establish a cause."


class Evidence(BaseModel):
    source: str  # a tool name or a knowledge document id
    observation: str
    timestamp: str | None = None


class Grounded(BaseModel):
    """The claims the backend checks, shared by every conclusion of the agent."""

    evidence: list[Evidence]
    knowledge_sources: list[str]  # knowledge document ids
    confidence: Confidence
    insufficient_evidence: bool


class Finding(Grounded):
    """What the model concludes about a problem: the part of an IncidentReport it fills in itself."""

    node_id: str | None = None
    gpu_index: int | None = None
    category: IncidentCategory = Field(description=CATEGORY_HELP)
    severity: Severity
    symptoms: list[str]
    hypotheses: list[str]
    probable_root_cause: str | None


class IncidentReport(Finding):
    """A Finding the backend has checked and filed."""

    incident_id: str
    action_ids: list[str] = []  # the ActionProposals filed during the investigation
    created_at: datetime | None = None  # set by the backend

    @field_validator("category", mode="before")
    @classmethod
    def _legacy_category(cls, value: object) -> object:
        """Reports filed before the categories were fixed had free text: they read as "other"."""
        return value if value in get_args(IncidentCategory) else "other"


class Answer(Grounded):
    """The reply to a free-form question. An IncidentReport is filed too only when the agent finds a real problem."""

    answer: str
    related_incident_id: str | None = None


class Correction(BaseModel):
    """What a person says an incident really was, after the agent got it wrong."""

    category: IncidentCategory = Field(description=CATEGORY_HELP)
    note: str = ""  # what was really going on, in the person's words


GENERIC_TITLES = {"conclusion", "lesson", "lesson learned", "lessons learned", "note", "summary", "mistake"}


class LessonDraft(BaseModel):
    """The part of a lesson the model writes about one of its own mistakes."""

    title: str  # what the lesson is about, in at least three words
    symptoms: list[str]  # what was seen
    telling_evidence: list[str]  # what should have told the two apart: readings with their numbers
    # checkable conditions, each a metric, a comparison and a number: "VRAM used under 80% of total for 15 min"
    applies_when: list[str] = Field(min_length=1)
    does_not_apply_when: list[str]  # the look-alikes where this lesson would be wrong
    rule_of_thumb: str  # what to do next time, general enough for other nodes and jobs

    @field_validator("title")
    @classmethod
    def _real_title(cls, title: str) -> str:
        if len(title.split()) < 3 or title.strip().strip(".:").lower() in GENERIC_TITLES:
            raise ValueError("a lesson's title says what it is about, in at least three words")
        return title


class Lesson(LessonDraft):
    """A lesson as kept in the knowledge base: the model's draft, with what it concluded and what was really true
    filled in by the backend from the report and the correction, so the two can't be mixed up."""

    concluded: str
    actually: str

    def text(self) -> str:
        """The lesson as plain text for the knowledge base, its title on the first line."""
        return "\n\n".join(
            [
                f"Lesson: {self.title}",
                "Symptoms: " + "; ".join(self.symptoms),
                f"I concluded: {self.concluded}",
                f"It actually was: {self.actually}",
                "What tells them apart: " + "; ".join(self.telling_evidence),
                "Applies when: " + "; ".join(self.applies_when),
                "Does not apply when: " + "; ".join(self.does_not_apply_when),
                f"Next time: {self.rule_of_thumb}",
            ]
        )
