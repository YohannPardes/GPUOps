"""The agent's tools: read tools return the backend's facts, action tools only file proposals."""

from typing import Any, get_args

import pytest
from langchain_core.tools import BaseTool

from gpuops.agent.loop import Trace
from gpuops.agent.tools import Backend, make_tools
from gpuops.domain.actions import ActionKind
from tests.modules.agent_backend import FAILED, SPEC, RecordingProposals, make_backend


@pytest.fixture
def proposals() -> RecordingProposals:
    return RecordingProposals()


@pytest.fixture
def backend(proposals: RecordingProposals) -> Backend:
    return make_backend(proposals)


def call(tools: list[BaseTool], name: str, **args: Any) -> str:
    [found] = [t for t in tools if t.name == name]
    return str(found.invoke(args))


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("get_fleet_status", {}, "97"),  # the node's latest CPU reading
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


def test_retrieved_documents_are_recorded(backend: Backend) -> None:
    trace = Trace()

    call(make_tools(backend, trace), "search_knowledge", query="GPU underutilized CPU saturated")

    assert trace.docs_retrieved == {"rb-dataloader"}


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


def test_there_is_one_action_tool_per_action_kind() -> None:
    assert set(ACTION_CALLS) == set(get_args(ActionKind))


@pytest.mark.parametrize("kind", list(ACTION_CALLS))
def test_action_tools_only_file_a_proposal(backend: Backend, proposals: RecordingProposals, kind: str) -> None:
    trace = Trace()
    tools = make_tools(backend, trace, incident_id="INC-7")

    said = call(tools, kind, reason="because", **ACTION_CALLS[kind])

    [proposal] = proposals.filed
    assert proposal.kind == kind
    assert proposal.incident_id == "INC-7"
    assert proposal.reason == "because"
    assert trace.actions_filed == [proposal.id]
    assert proposal.id in said and "approval" in said  # the model learns what happens next
    assert backend.jobs.get("j-1") == FAILED  # nothing was done
