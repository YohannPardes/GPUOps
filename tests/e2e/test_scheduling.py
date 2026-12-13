"""Jobs are placed deterministically across the fleet; renting a cloud GPU only happens after approval."""

from tests.e2e.conftest import MakeE2E


def test_jobs_run_queue_and_reject_by_free_vram(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    e2e.push(vram_used_gb=0.5)
    training = e2e.submit(name="training", estimated_vram_gb=18)
    embedding = e2e.submit(name="embeddings", estimated_vram_gb=14)  # 32 - 2 reserve - 18 = 12 GB left
    too_big = e2e.submit(name="llm-70b", estimated_vram_gb=40)  # bigger than any GPU, cloud not allowed
    e2e.tick()

    assert e2e.job(training["id"])["placement"] == {
        "decision": "run",
        "node_id": "workstation",
        "gpu_indices": [0],
        "reason": e2e.job(training["id"])["placement"]["reason"],
    }
    assert e2e.job(embedding["id"])["status"] == "queued"
    assert e2e.job(too_big["id"])["status"] == "rejected"

    # the node agent picks up its assignment and later reports the job done
    assigned = e2e.client.get("/api/nodes/workstation/assignments").json()
    assert [job["id"] for job in assigned] == [training["id"]]
    e2e.report_job("workstation", training["id"], "running")
    e2e.report_job("workstation", training["id"], "succeeded", exit_code=0)
    e2e.tick()

    assert e2e.job(training["id"])["status"] == "succeeded"
    assert e2e.job(embedding["id"])["placement"]["node_id"] == "workstation"  # the freed VRAM lets it run
    assert e2e.llm.calls == 0


def test_a_job_too_big_for_local_gpus_bursts_to_cloud_only_after_approval(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="finetune-34b", estimated_vram_gb=60, allow_cloud=True, max_cost_per_hour=2.0)
    e2e.tick()

    # nothing is rented yet: a provision_node proposal waits for the administrator
    assert e2e.job(job["id"])["status"] == "queued"
    pending = e2e.actions(status="pending")
    assert [a["kind"] for a in pending] == ["provision_node"]
    assert pending[0]["permission"] == "approval"
    assert len(e2e.notifier.approvals) == 1
    assert [n for n in e2e.client.get("/api/fleet").json() if n["kind"] == "cloud"] == []

    assert e2e.client.post(f"/api/actions/{pending[0]['id']}/approve").status_code == 200
    assert e2e.client.post(f"/api/actions/{pending[0]['id']}/approve").status_code == 409  # approved once only
    e2e.tick()

    cloud = [n for n in e2e.client.get("/api/fleet").json() if n["kind"] == "cloud"]
    assert len(cloud) == 1  # one node rented, even though approve was sent twice
    assert cloud[0]["gpus"][0]["model"] == "a100-80gb"
    assert e2e.job(job["id"])["placement"]["node_id"] == cloud[0]["id"]


def test_a_cloud_job_over_its_cost_cap_is_rejected_without_asking(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="finetune-34b", estimated_vram_gb=60, allow_cloud=True, max_cost_per_hour=1.0)  # offer: 1.6
    e2e.tick()

    assert e2e.job(job["id"])["status"] == "rejected"
    assert "cost" in e2e.job(job["id"])["placement"]["reason"]
    assert e2e.actions() == []
    assert e2e.notifier.approvals == []
