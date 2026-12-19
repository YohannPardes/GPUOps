"""Jobs are placed by free VRAM across the fleet; renting a cloud GPU only happens after approval. No LLM involved."""

from gpuops.api.schemas import JobView
from tests.e2e.conftest import FLEET, MakeE2E

LOCAL_FREE_GB = FLEET.gpu_models["rtx-5090"].vram_gb - FLEET.defaults.vram_reserve_gb  # 30


def test_jobs_run_queue_or_are_rejected_by_free_vram(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    first = e2e.submit(name="training", estimated_vram_gb=LOCAL_FREE_GB - 12)
    second = e2e.submit(name="embeddings", estimated_vram_gb=14)  # doesn't fit next to the first
    too_big = e2e.submit(name="llm-70b", estimated_vram_gb=LOCAL_FREE_GB + 10)  # never fits, cloud not allowed
    e2e.settle()

    assert e2e.job(first.id).status == "assigned"
    assert e2e.job(second.id).status == "queued"
    assert e2e.job(too_big.id).status == "rejected"

    # the node agent picks up its assignment and later reports the job done
    [assignment] = e2e.orders("workstation").start
    assert assignment.job_id == first.id
    assert assignment.gpu_indices == [0]
    e2e.start(first.id)
    e2e.report_job("workstation", first.id, "succeeded", exit_code=0)
    e2e.settle()

    assert e2e.job(first.id).status == "succeeded"
    assert e2e.job(second.id).status == "assigned"  # the freed VRAM lets it run
    assert e2e.llm.calls == 0


def test_a_job_too_big_for_local_gpus_bursts_to_cloud_only_after_approval(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="finetune-34b", estimated_vram_gb=LOCAL_FREE_GB + 30, allow_cloud=True, max_cost_per_hour=2.0)
    e2e.settle()

    # nothing is rented yet: one proposal waits for the administrator, however many cycles pass
    assert e2e.job(job.id).status == "queued"
    [proposal] = e2e.actions(status="pending")
    assert proposal.kind == "provision_node"
    assert proposal.permission == "approval"
    assert [n.action_ids for n in e2e.notifier.sent if n.action_ids] == [[proposal.id]]
    assert [n for n in e2e.fleet() if n.kind == "cloud"] == []

    assert e2e.client.post(f"/api/actions/{proposal.id}/approve").status_code == 200
    assert e2e.client.post(f"/api/actions/{proposal.id}/approve").status_code == 409  # approved once only
    e2e.settle()

    [cloud] = [n for n in e2e.fleet() if n.kind == "cloud"]
    assert [g.model for g in cloud.gpus] == ["a100-80gb"]

    # the rented node's agent comes online and reports, then the job is placed on it
    e2e.push(node_id=cloud.id, vram_used_gb=0.5, vram_total_gb=FLEET.gpu_models["a100-80gb"].vram_gb)
    e2e.settle()
    assert e2e.job(job.id).status == "assigned"
    assert [a.job_id for a in e2e.orders(cloud.id).start] == [job.id]


def test_a_cloud_job_over_its_cost_cap_is_rejected_without_asking(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    cheapest = min(o.cost_per_hour for o in FLEET.cloud.providers["simulated"].offers)
    job = e2e.submit(
        name="finetune-34b", estimated_vram_gb=LOCAL_FREE_GB + 30, allow_cloud=True, max_cost_per_hour=cheapest / 2
    )
    e2e.settle()

    assert e2e.job(job.id).status == "rejected"
    assert e2e.actions() == []
    assert [n for n in e2e.notifier.sent if n.action_ids] == []


def test_the_job_list_comes_in_pages_in_the_order_jobs_are_offered_a_gpu(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    submitted = [e2e.submit(name=f"job-{i}", estimated_vram_gb=4) for i in range(5)]  # same importance: oldest first

    def page(**params: int) -> list[str]:
        response = e2e.client.get("/api/jobs", params=params)
        assert response.status_code == 200, response.text
        return [JobView.model_validate(j).id for j in response.json()]

    assert page() == [j.id for j in submitted]
    assert page(limit=2) + page(limit=2, offset=2) + page(limit=2, offset=4) == page()
    assert page(offset=5) == []
    assert e2e.client.get("/api/jobs", params={"limit": 0}).status_code == 422
    assert e2e.client.get("/api/jobs", params={"offset": -1}).status_code == 422
