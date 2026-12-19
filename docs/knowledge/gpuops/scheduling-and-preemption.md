---
title: "How GPUOps places jobs: VRAM, importance and preemption"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/docs/modules/scheduler.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# How GPUOps places jobs: VRAM, importance and preemption

## Admission control on free VRAM
A GPU's free VRAM is its total, minus the reserve kept free on every GPU (defaults.vram_reserve_gb in fleet.yaml, 2 GB), minus the larger of what is measured in use and what GPUOps has committed to its jobs. A process outside GPUOps still counts, through the measured value. A job fits on a GPU when its estimated_vram_gb fits in that free VRAM. Offline GPUs are never used.

## Placement decisions
For each queued job, highest importance first and then oldest, the scheduler decides:
- run: it fits now on a GPU (or several GPUs of one node).
- preempt: it fits once some lower jobs stop at their next checkpoint.
- queue: it may fit later, for example when a running job ends.
- reject: no GPU it may use could hold it, even empty.
- cloud: it would be rejected, but a cloud GPU could be rented for it (allow_cloud). A rental is proposed and waits for approval.
Among GPUs that fit, it picks the one that stops the fewest jobs, then the cheapest (owned GPUs cost 0, so they win over cloud), then the one with the least VRAM left over (best fit).

## Why is my job still queued?
Usually no GPU has enough free VRAM right now and no running job may be preempted for it. Check the fleet's free VRAM, the jobs running, and the job's importance. Ask the chat "where would this job go?" (estimate_job_resources) to see the scheduler's reason. A job needing more GPUs than any single node has, or more VRAM than any allowed GPU, is rejected instead, or proposed for the cloud if allow_cloud is set.

## Importance levels (0 to 5)
Every job has an importance from 0 to 5; the default is 2. The queue runs the most important job first. Importance 5 is for deadline work: it stops any lower job that can checkpoint, whatever its progress. Importance 0 is background work: placed last, it yields to anything above it. Changing the importance of a job already queued or running always needs a person's approval.

## When a running job is preempted
A job may stop a running job only when the victim is checkpointable and has lower importance. For a job of importance 1 to 4, the victim is spared if any of these holds (config.yaml, scheduling section):
- its progress is at least spare_if_progress_at_least (0.8),
- it has less than spare_if_remaining_under_minutes (60) left at its current pace,
- it resumed less than resume_protection_minutes (10) ago.
Victims are taken least important first, then largest first, and only as many as needed. The victim saves at its next checkpoint, exits with code 75 and goes back to the queue with its progress; it resumes later from its resume folder. While victims checkpoint, the waiting job holds the VRAM they will free.

## Moving and cancelling jobs
move_job stops a running checkpointable job at its next checkpoint and places it again. cancel_job ends a queued job at once, or tells the node to kill a placed one. Both need a person's approval when the agent proposes them.
