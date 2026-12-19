---
title: "Submitting GPU jobs to GPUOps: the job spec"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/docs/modules/scheduler.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# Submitting GPU jobs to GPUOps

## How to submit a job
Send a JobSpec to POST /api/jobs, or describe the job in plain language to POST /api/jobs/from-text (or the chat), which drafts a JobSpec for you to confirm. The job is stored as queued and placed on the next scheduler cycle (the tick runs every 5 seconds).

## JobSpec fields
- name: the job's name. Past runs with the same name build its profile (how many runs, how many failed, average duration).
- command: what the node agent runs, as a list, for example ["python", "train.py"]. It runs in the node agent's working directory.
- estimated_vram_gb (required, above 0): VRAM the job needs on each GPU. Admission control uses it, so underestimating it can lead to CUDA out-of-memory errors.
- estimated_duration_minutes: optional, for time estimates.
- gpus (default 1): how many GPUs. All of them must be on the same node, and each must have estimated_vram_gb free.
- importance (0 to 5, default 2): queue order and preemption rights. See the importance and preemption document.
- exclusive_gpu (default false): only place the job on a GPU with nothing else committed to it.
- checkpointable (default false): the job calls gpuops_job.checkpoint and can be stopped and resumed. Only checkpointable jobs are ever preempted or moved.
- checkpoint_every_minutes: a hint of how often the job checkpoints, used until it has checkpointed twice.
- allow_cloud (default false): the job may run on a rented cloud GPU.
- max_cost_per_hour: the most the job may cost per hour on a cloud GPU.

## Job states
queued, then assigned (placed on a node), running, then succeeded or failed. A running job asked to stop (preempted or moved) goes to stopping, checkpoints, and returns to queued with its progress. A job that no GPU could ever hold is rejected. Any active job can be cancelled.

## Exit codes and logs
The node agent reads the job's exit code: 0 is succeeded, 75 is checkpointed (stopped at a checkpoint on request), anything else is failed. The job's stdout and stderr go to output.log, and the chat can read the tail with get_job_logs. A failed job is investigated by the agent, which files an incident report.

## Making a job checkpointable with gpuops_job
```python
from gpuops_job import checkpoint, resume_dir

start = load(resume_dir() / "last.pt") if (resume_dir() / "last.pt").exists() else 0
for epoch in range(start, n_epochs):
    train_one_epoch()
    checkpoint(save_and_stop=lambda: save(resume_dir() / "last.pt"), progress=(epoch + 1) / n_epochs)
```
Call checkpoint() wherever the job can stop safely and mark the job checkpointable: true. Every run of the same job gets the same resume folder. If a stop was requested, checkpoint() calls save_and_stop and exits with code 75. The job sees only its assigned GPUs: CUDA_VISIBLE_DEVICES is set for it, with CUDA_DEVICE_ORDER=PCI_BUS_ID so the numbers match NVML's.
