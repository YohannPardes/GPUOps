"""Small typed decisions (route, triage, classify, check), and which answerers to try for each kind of need."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class YesNo(BaseModel):
    type: Literal["yes_no"] = "yes_no"
    instructions: str
    default: bool | None = None  # the hard-coded answer, if the code has one


class Choice(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    options: dict[str, str] = Field(min_length=2)  # option key -> what it means
    default: str | None = None  # an option key


class Score(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    levels: list[str] = Field(min_length=2, max_length=10)  # lowest first
    default: float | None = None  # a level index


Question = Annotated[YesNo | Choice | Score, Field(discriminator="type")]


class Decision(BaseModel):
    """yes_no: value is a bool. choice: an option key. score: the expected level index (may be fractional)."""

    value: bool | str | float
    confidence: float = Field(ge=0, le=1)  # callers compare it to their threshold from config.yaml
    probabilities: dict[str, float] = {}  # choice: per option key


# "rules": answers from the questions' defaults, which the caller's own logic may set before asking.
Answerer = Literal["rules", "jev", "llm", "ollama"]


class DecisionRoutes(BaseModel):
    """The decisions section of config.yaml: for each kind of need, the answerers to try in order. Jev is never
    the only one."""

    fast: list[Answerer] = Field(default=["jev", "llm", "ollama"], min_length=1)
    cheap: list[Answerer] = Field(default=["ollama", "jev", "llm"], min_length=1)
    quality: list[Answerer] = Field(default=["llm", "ollama", "rules"], min_length=1)
    complex: list[Answerer] = Field(default=["ollama", "llm", "rules"], min_length=1)
    routing: list[Answerer] = Field(default=["rules", "jev", "llm"], min_length=1)


class TriageConfig(BaseModel):
    """The triage section of config.yaml: how sure a decision must be before the system acts on it."""

    min_confidence: float = Field(default=0.8, ge=0, le=1)  # below it, the safe default wins (investigate, keep)
    dedup_window_minutes: float = Field(default=60, gt=0)  # incidents this recent on the same node may be repeats


class Screening(BaseModel):
    """Whether an anomaly or a failed job is worth the agent's investigation, and why not."""

    investigate: bool
    reason: str = ""  # why it isn't investigated
    duplicate_of: str | None = None  # the incident it repeats
    failure: str | None = None  # a failed job's classified cause
