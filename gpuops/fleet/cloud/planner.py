"""Turns jobs waiting for a cloud node into rental proposals: the cloud-burst flow that crosses the scheduler,
the cloud and the actions modules. Renting itself waits for a person's approval of the provision_node action."""

from gpuops.actions.service import ActionService
from gpuops.domain.actions import ProvisionNode
from gpuops.fleet.cloud.burst import CloudBurst
from gpuops.scheduler.scheduler import Scheduler


class BurstPlanner:
    def __init__(self, scheduler: Scheduler, burst: CloudBurst, actions: ActionService) -> None:
        self._scheduler = scheduler
        self._burst = burst
        self._actions = actions

    def plan(self) -> None:
        """For each queued job placed "cloud", propose renting the cheapest offer that holds it, once per run of the
        job. A job whose rental a person rejected is cancelled. A job with no offer right now (the fleet's cloud
        limits are used up) keeps waiting."""
        for job in self._scheduler.jobs("queued"):
            if job.placement is None or job.placement.decision != "cloud":
                continue
            offer = self._burst.cheapest_offer(job.spec)
            if offer is None:
                continue
            rental = ProvisionNode(provider=offer.provider, offer_id=offer.offer_id, job_id=job.id)
            reason = (
                f"{job.spec.name} needs {job.spec.estimated_vram_gb:g} GB on {job.spec.gpus} GPU(s), more than the "
                f"fleet has: rent {offer.gpus}x {offer.model} from {offer.provider} at ${offer.cost_per_hour:g}/h"
            )
            # one proposal per run of the job: proposing again returns the one already filed
            proposal = self._actions.propose(rental, reason, idempotency_key=f"burst:{job.id}:{job.resume_count}")
            if proposal.status == "rejected":
                self._scheduler.cancel(job.id)
