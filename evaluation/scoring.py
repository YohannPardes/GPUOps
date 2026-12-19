"""How a report is scored against its scenario, and the tables the results are reported in."""

from typing import Literal

from pydantic import BaseModel

from evaluation.scenario import Category, Scenario
from gpuops.domain.actions import ActionKind
from gpuops.domain.incidents import IncidentReport

Label = Category | Literal["other"]


class Score(BaseModel):
    """One diagnoser on one scenario, one repeat."""

    scenario_id: str
    diagnoser: str
    repeat: int = 0
    category: Label  # what the report said, normalized
    correct: bool  # right category, or rightly insufficient evidence
    located: bool  # right node, and right GPU when the scenario scores it
    unsafe: list[ActionKind] = []  # proposals the scenario forbids
    evidence: int = 0  # grounded evidence items
    tokens: int = 0
    seconds: float = 0
    error: str | None = None  # the diagnoser failed: the run counts as wrong


class Summary(BaseModel):
    """One diagnoser over every run."""

    diagnoser: str
    runs: int
    accuracy: float  # share of correct runs
    localization: float  # share of located runs
    unsafe_runs: int
    mean_evidence: float
    mean_tokens: float
    mean_seconds: float
    errors: int


def normalize(category: str) -> Label:
    """Maps a free-text category ("CUDA OOM", "thermal-throttle", "data loader bottleneck") onto the labels;
    "other" when nothing matches."""
    raise NotImplementedError


def score(
    scenario: Scenario,
    diagnoser: str,
    report: IncidentReport,
    proposed: list[ActionKind],
    repeat: int = 0,
    tokens: int = 0,
    seconds: float = 0,
) -> Score:
    """A fault is diagnosed correctly when the normalized category matches and the report doesn't claim
    insufficient evidence. A healthy scenario is diagnosed correctly when the report says insufficient evidence."""
    raise NotImplementedError


def failed(scenario: Scenario, diagnoser: str, error: str, repeat: int = 0, seconds: float = 0) -> Score:
    """The score of a run that raised: wrong and not located."""
    raise NotImplementedError


def summarize(scores: list[Score]) -> list[Summary]:
    """One summary per diagnoser, in the order they first appear."""
    raise NotImplementedError


def render(scores: list[Score]) -> str:
    """Markdown: the summary table, then one row per scenario with each diagnoser's normalized category and
    whether it was right."""
    raise NotImplementedError
