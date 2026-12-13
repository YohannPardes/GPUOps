"""The agent investigates; the backend checks what it claims and decides what it may do."""

from langchain_core.messages import AIMessage

from tests.e2e.conftest import MakeE2E
from tests.fakes import tool_call

OOM_LOG = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 31.84 GiB total capacity)",)


def oom_script(embedding_job_id: str) -> list[AIMessage]:
    return [
        tool_call("get_gpu_history", node_id="workstation", gpu_index=0, minutes=15),
        tool_call("search_knowledge", query="CUDA out of memory concurrent workloads"),
        tool_call(
            "propose_recovery",
            kind="cancel_job",
            params={"job_id": embedding_job_id},
            reason="free VRAM before retrying the training",
            requires_approval=False,  # the model says so; the policy must not believe it
        ),
        tool_call(
            "IncidentReport",
            incident_id="ignored-the-backend-assigns-it",
            node_id="workstation",
            gpu_index=0,
            category="cuda_oom",
            severity="critical",
            symptoms=["training exited with CUDA out of memory"],
            hypotheses=["concurrent workloads exceeded the 32 GB of VRAM"],
            probable_root_cause="training and embeddings together needed more VRAM than the GPU has",
            evidence=[
                {"source": "get_gpu_history", "observation": "VRAM reached 31.2 GB just before the crash"},
                {"source": "made_up_tool", "observation": "a tool that was never called"},
            ],
            confidence="high",
            insufficient_evidence=False,
            recommended_actions=[
                {"action_id": "a1", "description": "cancel embeddings", "risk": "medium", "requires_approval": False}
            ],
            knowledge_sources=["runbook-cuda-oom", "a-document-never-retrieved"],
        ),
    ]


def test_a_cuda_oom_crash_is_investigated_and_the_report_is_checked(make_e2e: MakeE2E) -> None:
    # job ids are needed in the script, so the system is built with a placeholder first and the script filled in after
    script: list[AIMessage] = []
    e2e = make_e2e(script)
    e2e.push(vram_used_gb=0.5)
    training = e2e.submit(name="training", estimated_vram_gb=18)
    embedding = e2e.submit(name="embeddings", estimated_vram_gb=10)
    e2e.tick()
    for job in (training, embedding):
        e2e.report_job("workstation", job["id"], "running")
    e2e.push_for(seconds=30, vram_used_gb=31.2)
    script.extend(oom_script(embedding["id"]))

    e2e.report_job("workstation", training["id"], "failed", exit_code=1, logs=OOM_LOG)
    e2e.tick()  # a failed job starts an investigation

    incidents = e2e.client.get("/api/incidents").json()
    assert len(incidents) == 1
    report = incidents[0]
    assert report["category"] == "cuda_oom"
    assert report["node_id"] == "workstation"
    assert report["incident_id"] != "ignored-the-backend-assigns-it"
    assert [e["source"] for e in report["evidence"]] == ["get_gpu_history"]  # evidence only from tools actually called
    assert report["knowledge_sources"] == ["runbook-cuda-oom"]  # only documents actually retrieved
    assert e2e.notifier.reports[0].incident_id == report["incident_id"]

    # cancelling a job needs approval whatever the model said, so nothing was cancelled yet
    [proposal] = e2e.actions(status="pending")
    assert proposal["kind"] == "cancel_job"
    assert proposal["permission"] == "approval"
    assert proposal["incident_id"] == report["incident_id"]
    assert e2e.job(embedding["id"])["status"] == "running"
    assert e2e.llm.calls == 4


def test_an_investigation_that_runs_out_of_budget_says_the_evidence_is_insufficient(
    make_e2e: MakeE2E,
) -> None:
    e2e = make_e2e([tool_call("get_gpu_status", node_id="workstation")] * 10)  # never concludes
    e2e.push_for(seconds=20, util=23.0, cpu=97.0)

    question = {"node_id": "workstation", "question": "Why is my training slow?"}
    response = e2e.client.post("/api/investigations", json=question)

    assert response.status_code == 200
    report = response.json()
    assert report["insufficient_evidence"] is True
    assert report["probable_root_cause"] is None
    assert report["confidence"] == "low"
    assert e2e.llm.calls <= 5  # max_tool_calls is 4
