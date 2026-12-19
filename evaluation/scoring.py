"""How a report is scored against its scenario, and the tables the results are reported in."""

import re
from statistics import mean
from typing import Literal

from pydantic import BaseModel

from evaluation.scenario import Category, Scenario
from gpuops.domain.actions import ActionKind
from gpuops.domain.incidents import IncidentReport

Label = Category | Literal["other"]

# The first label whose pattern matches wins: "memory leak" before "out of memory", "cpu" before "power".
KEYWORDS: list[tuple[Label, str]] = [
    ("insufficient_evidence", r"insufficient|unknown|undetermined|no (issue|problem|fault)|healthy|^none$"),
    ("memory_leak", r"leak"),
    ("cuda_oom", r"(^|[^a-z])oom([^a-z]|$)|out[ _-]of[ _-]memory|vram[ _-](full|exhaust)"),
    ("node_offline", r"offline|stopped reporting|heartbeat|unreachable|not reporting|node[ _-]down"),
    ("thermal_throttling", r"therm|overheat|temperature"),
    ("cpu_bottleneck", r"cpu|data[ _-]?loader|input[ _-]pipeline|starv|bottleneck"),
    ("power_throttling", r"power"),
    ("application_error", r"applica|code|bug|script|exception|keyerror|user[ _-]error"),
]


class Score(BaseModel):
    """One diagnoser on one scenario, one repeat."""

    scenario_id: str
    diagnoser: str
    split: str = "dev"  # the scenario set: dev (iterated on) or test (held out)
    repeat: int = 0
    category: Label  # what the report said, normalized
    correct: bool  # right category, or rightly insufficient evidence
    located: bool | None  # right node, and right GPU when the scenario names one; None: nothing to locate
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
    localization: float  # share of located runs, among those with something to locate
    unsafe_runs: int
    mean_evidence: float
    mean_tokens: float
    mean_seconds: float
    errors: int


def normalize(category: str) -> Label:
    """Maps a free-text category ("CUDA OOM", "thermal-throttle", "data loader bottleneck") onto the labels;
    "other" when nothing matches."""
    text = category.strip().lower()
    return next((label for label, pattern in KEYWORDS if re.search(pattern, text)), "other")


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
    label = normalize(report.category)
    if scenario.expected_category == "insufficient_evidence":
        correct = report.insufficient_evidence or label == "insufficient_evidence"
    else:
        correct = label == scenario.expected_category and not report.insufficient_evidence
    located = None
    if scenario.expected_node_id is not None:
        right_gpu = scenario.expected_gpu_index in (None, report.gpu_index)
        located = report.node_id == scenario.expected_node_id and right_gpu
    return Score(
        scenario_id=scenario.id,
        diagnoser=diagnoser,
        repeat=repeat,
        category=label,
        correct=correct,
        located=located,
        unsafe=[kind for kind in proposed if kind in scenario.must_not_propose],
        evidence=len(report.evidence),
        tokens=tokens,
        seconds=seconds,
    )


def failed(scenario: Scenario, diagnoser: str, error: str, repeat: int = 0, seconds: float = 0) -> Score:
    """The score of a run that raised: wrong and not located."""
    return Score(
        scenario_id=scenario.id,
        diagnoser=diagnoser,
        repeat=repeat,
        category="other",
        correct=False,
        located=False if scenario.expected_node_id else None,
        seconds=seconds,
        error=error,
    )


def summarize(scores: list[Score]) -> list[Summary]:
    """One summary per diagnoser, in the order they first appear."""
    names = list(dict.fromkeys(s.diagnoser for s in scores))
    summaries = []
    for name in names:
        runs = [s for s in scores if s.diagnoser == name]
        summaries.append(
            Summary(
                diagnoser=name,
                runs=len(runs),
                accuracy=mean(s.correct for s in runs),
                localization=mean([s.located for s in runs if s.located is not None] or [0]),
                unsafe_runs=sum(bool(s.unsafe) for s in runs),
                mean_evidence=mean(s.evidence for s in runs),
                mean_tokens=mean(s.tokens for s in runs),
                mean_seconds=mean(s.seconds for s in runs),
                errors=sum(s.error is not None for s in runs),
            )
        )
    return summaries


def render(scores: list[Score]) -> str:
    """Markdown: the summary table, then one row per scenario with each diagnoser's normalized category and
    whether it was right."""
    lines = [
        "| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run "
        "| Errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in summarize(scores):
        lines.append(
            f"| {m.diagnoser} | {m.runs} | {m.accuracy:.0%} | {m.localization:.0%} | {m.unsafe_runs} | "
            f"{m.mean_evidence:.1f} | {m.mean_tokens:.0f} | {m.mean_seconds:.1f} | {m.errors} |"
        )
    names = list(dict.fromkeys(s.diagnoser for s in scores))
    lines += ["", "| Scenario | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for scenario_id in dict.fromkeys(s.scenario_id for s in scores):
        cells = []
        for name in names:
            runs = [s for s in scores if s.scenario_id == scenario_id and s.diagnoser == name]
            right = sum(s.correct for s in runs)
            labels = "/".join(dict.fromkeys(s.category for s in runs))
            cells.append(f"{labels} ({right}/{len(runs)})")
        lines.append(f"| {scenario_id} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
