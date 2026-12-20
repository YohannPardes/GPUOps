# Node agent and checkpoint helper

The node agent runs on each GPU machine listed in `fleet.yaml`. It sends the machine's telemetry to the control
plane, runs the jobs the scheduler places on it, and stops a job at its next checkpoint when the scheduler asks.
`gpuops_job` is the small helper a job imports to support those checkpoints.

## Run it

Run it natively, since it needs the GPU driver:

```sh
uv sync --group node             # NVML and psutil
GPUOPS_COLLECTOR_TOKEN=... uv run python -m gpuops.node_agent.main --node workstation --control-plane http://<server>:8000
```

On Windows PowerShell, set the token first with `$env:GPUOPS_COLLECTOR_TOKEN="..."`. `--node` is the node's `id` in
`fleet.yaml`. The agent samples telemetry every 2 seconds (`--interval`), runs the jobs placed on its node, and keeps
each job's logs and checkpoints under `var/jobs` (`--work-dir`). Jobs that should be preemptible call
`gpuops_job.checkpoint(...)` (see [the scheduler doc](../../docs/modules/scheduler.md)).

## Make a job preemptible

```python
from gpuops_job import checkpoint, resume_dir

for epoch in range(start_epoch, n_epochs):
    train_one_epoch()
    checkpoint(save_and_stop=lambda: torch.save(state, resume_dir() / "last.pt"), progress=epoch / n_epochs)
```

Submit it with `"checkpointable": true`. A job that never calls `checkpoint()` is never stopped; it is waited for.
Importance, preemption and the node protocol are described in [docs/modules/scheduler.md](../../docs/modules/scheduler.md),
and the telemetry sources in [docs/modules/telemetry.md](../../docs/modules/telemetry.md).
