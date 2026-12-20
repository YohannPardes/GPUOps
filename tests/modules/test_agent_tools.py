"""The agent's tools: read tools return the backend's facts, action tools only file proposals."""

import json
from datetime import timedelta
from typing import Any, get_args

import pytest
from langchain_core.tools import BaseTool

from gpuops.agent.loop import Trace
from gpuops.agent.tools import Backend, action_tools, read_tools
from gpuops.domain.actions import ActionKind
from tests.modules.agent_backend import FAILED, NOW, SPEC, RecordingProposals, make_backend


@pytest.fixture
def proposals() -> RecordingProposals:
    return RecordingProposals()


@pytest.fixture
def backend(proposals: RecordingProposals) -> Backend:
    return make_backend(proposals)


def make_tools(backend: Backend, trace: Trace, incident_id: str | None = None) -> list[BaseTool]:
    return read_tools(backend, trace) + action_tools(backend, trace, incident_id)


def call(tools: list[BaseTool], name: str, **args: Any) -> str:
    [found] = [t for t in tools if t.name == name]
    return str(found.invoke(args))


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("get_fleet_status", {}, "97"),  # the node's latest CPU reading
        ("get_telemetry_summary", {}, '"max": 97'),  # the peak CPU over the window
        ("get_telemetry_summary", {"node_id": "workstation", "minutes": 5}, '"utilization_pct"'),
        ("get_gpu_history", {"node_id": "workstation", "gpu_index": 0, "minutes": 15}, "74"),  # the peak temperature
        ("get_system_history", {"node_id": "workstation", "minutes": 15}, "99"),  # the peak CPU
        ("list_jobs", {"status": "failed"}, "j-1"),
        ("get_job_logs", {"job_id": "j-1"}, "CUDA out of memory"),
        ("get_job_profile", {"job_name": "training"}, "failed"),
        ("estimate_job_resources", {"spec": SPEC.model_dump()}, "5.9 GB free"),
        ("get_cloud_offers", {"min_vram_gb": 40}, "offer-a100"),
        ("search_knowledge", {"query": "GPU underutilized CPU saturated"}, "num_workers"),
    ],
)
def test_read_tools_return_the_backends_facts(backend: Backend, name: str, args: dict[str, Any], expected: str) -> None:
    trace = Trace()

    assert expected in call(make_tools(backend, trace), name, **args)
    assert trace.actions_filed == []  # reading never files anything


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_job_logs", {"job_id": "j-1", "tail": 0}),
        ("get_gpu_history", {"node_id": "workstation", "gpu_index": 0, "minutes": 1_000_000}),
        ("get_gpu_history", {"node_id": "workstation", "gpu_index": 0, "step_s": 0}),
        ("get_system_history", {"node_id": "workstation", "minutes": -5}),
        ("get_telemetry_summary", {"minutes": 24 * 60}),
    ],
)
def test_read_tools_refuse_arguments_out_of_range(backend: Backend, name: str, args: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        call(make_tools(backend, Trace()), name, **args)


def test_the_telemetry_summary_can_look_at_one_node(backend: Backend) -> None:
    tools = make_tools(backend, Trace())

    assert [n["node_id"] for n in json.loads(call(tools, "get_telemetry_summary", node_id="workstation"))] == [
        "workstation"
    ]
    assert json.loads(call(tools, "get_telemetry_summary", node_id="no-such-node")) == []


def test_list_jobs_gives_the_most_recent_ones_first_up_to_a_limit(backend: Backend) -> None:
    for minute in range(30):
        backend.jobs.save(
            FAILED.model_copy(update={"id": f"old-{minute}", "submitted_at": NOW - timedelta(minutes=minute + 1)})
        )

    jobs = json.loads(call(make_tools(backend, Trace()), "list_jobs", limit=5))

    assert [j["id"] for j in jobs] == ["j-1", "old-0", "old-1", "old-2", "old-3"]


def test_retrieved_documents_are_recorded(backend: Backend) -> None:
    trace = Trace()

    call(make_tools(backend, trace), "search_knowledge", query="GPU underutilized CPU saturated")

    assert trace.docs_retrieved == {"rb-dataloader"}


def test_knowledge_hits_carry_the_title_and_url_to_cite(backend: Backend) -> None:
    hits = json.loads(call(make_tools(backend, Trace()), "search_knowledge", query="GPU underutilized CPU saturated"))

    assert hits and all(h["title"] == "t" and "url" in h for h in hits)


def test_knowledge_can_be_searched_by_kind(backend: Backend) -> None:
    trace = Trace()

    call(make_tools(backend, trace), "search_knowledge", query="GPU underutilized", kind="incident")

    assert trace.docs_retrieved == set()  # no past incident is indexed


ACTION_CALLS: dict[str, dict[str, Any]] = {
    "schedule_job": {"spec": SPEC.model_dump()},
    "cancel_job": {"job_id": "j-1"},
    "move_job": {"job_id": "j-1"},
    "change_job_importance": {"job_id": "j-1", "importance": 4},
    "provision_node": {"provider": "simulated", "offer_id": "offer-a100"},
    "stop_node": {"node_id": "cloud-1"},
    "create_monitoring_rule": {
        "rule": {
            "name": "hot",
            "conditions": [{"metric": "gpu_temperature_c", "op": ">", "threshold": 85}],
            "severity": "warning",
            "action": "notify",
        }
    },
    "send_notification": {"severity": "warning", "title": "Training failed", "text": "Out of memory on GPU 0."},
}


def test_there_is_one_action_tool_per_action_kind(backend: Backend) -> None:
    assert set(ACTION_CALLS) == set(get_args(ActionKind))
    assert {t.name for t in action_tools(backend, Trace())} == set(get_args(ActionKind))


def test_no_read_tool_can_file_an_action(backend: Backend) -> None:
    assert not {t.name for t in read_tools(backend, Trace())} & set(get_args(ActionKind))


@pytest.mark.parametrize("kind", list(ACTION_CALLS))
def test_action_tools_only_file_a_proposal(backend: Backend, proposals: RecordingProposals, kind: str) -> None:
    trace = Trace()
    tools = make_tools(backend, trace, incident_id="INC-7")

    said = call(tools, kind, reason="because", **ACTION_CALLS[kind])

    [proposal] = proposals.filed
    assert proposal.kind == kind
    # the typed action carries exactly what the tool was given, so its handler reads the same fields
    assert proposal.action == type(proposal.action).model_validate(ACTION_CALLS[kind])
    assert proposal.incident_id == "INC-7"
    assert proposal.reason == "because"
    assert trace.actions_filed == [proposal.id]
    assert proposal.id in said and "approval" in said  # the model learns what happens next
    assert backend.jobs.get("j-1") == FAILED  # nothing was done
