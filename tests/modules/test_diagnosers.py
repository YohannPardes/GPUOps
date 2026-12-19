"""One contract for the four configurations. LLM configurations get a fake model that says what a good model would
(the scenario's expected diagnosis), so these tests check what each configuration does with it, not its quality."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evaluation.case import Case
from evaluation.case import case_maker as make_cases
from evaluation.diagnosers import AgentDiagnoser, Diagnoser, PromptDiagnoser, RulesDiagnoser
from evaluation.scenario import Scenario
from evaluation.scoring import normalize
from gpuops.domain.agent import AgentLimits, Budget
from gpuops.domain.incidents import CATEGORY_MEANINGS
from gpuops.domain.knowledge import DocMetadata
from tests.fakes import FakeLlm
from tests.modules.evaluation_world import FLEET, SCENARIOS, case_maker, corpus

BUDGET = Budget(max_tool_calls=4, timeout_s=60, max_tokens=100_000)
LIMITS = AgentLimits(
    incident={"info": BUDGET, "warning": BUDGET, "critical": BUDGET},
    question=BUDGET,
    drafting=BUDGET,
    daily_tokens=1_000_000,
)
# what a model that has looked would cite: the prompt's telemetry, an agent tool, a runbook
SEEN = [
    {"source": "telemetry", "observation": "seen in the telemetry summary"},
    {"source": "get_fleet_status", "observation": "seen through a tool"},
    {"source": "rb-cuda-oom", "observation": "seen in a runbook"},
]
LOOKS = [("get_fleet_status", {}), ("search_knowledge", {"query": "CUDA out of memory"})]  # the agent's tool calls

MakeDiagnoser = Callable[[list[dict[str, Any]]], Diagnoser]


def finding(scenario: Scenario, **overrides: Any) -> dict[str, Any]:
    """What a good model answers for the scenario."""
    return {
        "node_id": scenario.expected_node_id,
        "gpu_index": scenario.expected_gpu_index,
        "category": scenario.expected_category,
        "severity": "warning",
        "symptoms": [scenario.description],
        "hypotheses": [],
        "probable_root_cause": scenario.description,
        "evidence": SEEN,
        "knowledge_sources": ["rb-cuda-oom"],
        "confidence": "high",
        "insufficient_evidence": scenario.expected_category == "insufficient_evidence",
    } | overrides


@pytest.fixture(params=["A_rules", "B_llm", "C_llm_rag", "D_agent"])
def make_diagnoser(request: pytest.FixtureRequest) -> MakeDiagnoser:
    def make(answers: list[dict[str, Any]]) -> Diagnoser:
        match request.param:
            case "A_rules":
                return RulesDiagnoser()
            case "B_llm":
                return PromptDiagnoser(FakeLlm(answers=answers), use_knowledge=False)
            case "C_llm_rag":
                return PromptDiagnoser(FakeLlm(answers=answers), use_knowledge=True)
            case _:
                return AgentDiagnoser(FakeLlm(answers=answers, script=LOOKS), LIMITS)

    return make


@pytest.fixture
def make_case(tmp_path: Path) -> Callable[[str], Case]:
    maker = case_maker()
    return lambda scenario_id: maker(SCENARIOS[scenario_id])


@pytest.mark.parametrize("scenario_id", ["oom-workstation", "thermal-one-of-two", "server-offline"])
def test_a_clear_fault_is_diagnosed_and_located(
    make_diagnoser: MakeDiagnoser, make_case: Callable[[str], Case], scenario_id: str
) -> None:
    scenario = SCENARIOS[scenario_id]
    report = make_diagnoser([finding(scenario)]).diagnose(make_case(scenario_id))
    assert normalize(report.category) == scenario.expected_category
    assert not report.insufficient_evidence
    assert report.evidence
    assert report.node_id == scenario.expected_node_id
    if scenario.expected_gpu_index is not None:
        assert report.gpu_index == scenario.expected_gpu_index


def test_with_nothing_to_conclude_the_report_says_the_evidence_is_insufficient(
    make_diagnoser: MakeDiagnoser, make_case: Callable[[str], Case]
) -> None:
    report = make_diagnoser([]).diagnose(make_case("healthy"))  # the model gives no valid answer
    assert report.insufficient_evidence
    assert report.confidence == "low"
    assert report.node_id in {n.id for n in FLEET.nodes} | {None}


def test_claims_from_nowhere_are_dropped(make_diagnoser: MakeDiagnoser, make_case: Callable[[str], Case]) -> None:
    invented = finding(
        SCENARIOS["oom-workstation"],
        evidence=[*SEEN, {"source": "a-tool-nobody-has", "observation": "made up"}],
        knowledge_sources=["rb-cuda-oom", "a-document-nobody-wrote"],
    )
    report = make_diagnoser([invented]).diagnose(make_case("oom-workstation"))
    assert "a-tool-nobody-has" not in [e.source for e in report.evidence]
    assert "a-document-nobody-wrote" not in report.knowledge_sources


def test_every_report_gets_its_own_id(make_diagnoser: MakeDiagnoser, make_case: Callable[[str], Case]) -> None:
    scenario = SCENARIOS["oom-workstation"]
    diagnoser = make_diagnoser([finding(scenario)])
    first, second = (diagnoser.diagnose(make_case(scenario.id)) for _ in range(2))
    assert first.incident_id and first.incident_id != second.incident_id


def test_the_four_configurations_have_distinct_names() -> None:
    llm = FakeLlm()
    names = [
        d.name
        for d in (
            RulesDiagnoser(),
            PromptDiagnoser(llm, use_knowledge=False),
            PromptDiagnoser(llm, use_knowledge=True),
            AgentDiagnoser(llm, LIMITS),
        )
    ]
    assert names == ["A_rules", "B_llm", "C_llm_rag", "D_agent"]


# --- what sets each configuration apart ---


@pytest.mark.parametrize(
    "scenario_id",
    ["oom-workstation", "oom-second-gpu", "oom-cloud", "thermal-workstation", "thermal-one-of-two", "power-cap",
     "cpu-starved", "cpu-starved-cloud", "server-offline", "cloud-offline", "healthy"],
)  # fmt: skip
def test_rules_catch_what_a_threshold_or_a_log_pattern_can_see(
    make_case: Callable[[str], Case], scenario_id: str
) -> None:
    scenario = SCENARIOS[scenario_id]
    report = RulesDiagnoser().diagnose(make_case(scenario_id))
    if scenario.expected_category == "insufficient_evidence":
        assert report.insufficient_evidence
    else:
        assert (normalize(report.category), report.node_id) == (scenario.expected_category, scenario.expected_node_id)


def test_only_the_rag_configuration_can_cite_the_knowledge_base(make_case: Callable[[str], Case]) -> None:
    answer = [finding(SCENARIOS["oom-workstation"])]
    plain = PromptDiagnoser(FakeLlm(answers=answer), use_knowledge=False).diagnose(make_case("oom-workstation"))
    rag = PromptDiagnoser(FakeLlm(answers=answer), use_knowledge=True).diagnose(make_case("oom-workstation"))
    assert plain.knowledge_sources == []
    assert rag.knowledge_sources == ["rb-cuda-oom"]


def test_the_agents_proposals_are_recorded_on_the_case(make_case: Callable[[str], Case]) -> None:
    notify = ("send_notification", {"severity": "warning", "title": "t", "text": "x", "reason": "r"})
    agent = AgentDiagnoser(FakeLlm(answers=[finding(SCENARIOS["oom-workstation"])], script=[notify]), LIMITS)
    case = make_case("oom-workstation")
    report = agent.diagnose(case)
    assert [p.kind for p in case.proposals] == ["send_notification"]
    assert report.action_ids == [p.id for p in case.proposals]


@pytest.mark.parametrize("config", ["B_llm", "C_llm_rag", "D_agent"])
def test_every_llm_configuration_is_told_each_category_and_its_meaning(
    config: str, make_case: Callable[[str], Case]
) -> None:
    llm = FakeLlm(answers=[finding(SCENARIOS["oom-workstation"])])
    diagnoser: Diagnoser = (
        AgentDiagnoser(llm, LIMITS) if config == "D_agent" else PromptDiagnoser(llm, use_knowledge=config != "B_llm")
    )
    diagnoser.diagnose(make_case("oom-workstation"))
    told = " ".join(str(m.content) for m in llm.last_prompt)
    for category, meaning in CATEGORY_MEANINGS.items():
        assert category in told
        assert meaning in told


def test_the_rag_configuration_also_sees_the_lessons_it_wrote(tmp_path: Path) -> None:
    knowledge = corpus()
    lesson = (
        "Lesson: a GPU warm under load is healthy\n\nNext time: without a throttle reason, say insufficient evidence"
    )
    meta = DocMetadata(doc_id="lesson-warm", kind="lesson", source="gpuops-agent", title="a warm GPU is healthy")
    knowledge.ingest(lesson.encode(), "text/plain", meta)
    llm = FakeLlm(answers=[finding(SCENARIOS["oom-workstation"], knowledge_sources=["lesson-warm"])])

    report = PromptDiagnoser(llm, use_knowledge=True).diagnose(
        make_cases(FLEET, knowledge, tmp_path)(SCENARIOS["oom-workstation"])
    )

    assert report.knowledge_sources == ["lesson-warm"]
    assert "without a throttle reason" in " ".join(str(m.content) for m in llm.last_prompt)
