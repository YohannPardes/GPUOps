# Scheduler, node agent and checkpoint helper

Where GPU jobs run, when a job stops so that a more important one can run, and how the jobs on each GPU machine are started, stopped and reported. This part is deterministic and never calls an LLM. The agent can suggest a change, and this code decides.

| Part | Code | Runs on |
|---|---|---|
| Scheduler (job lifecycle) | `gpuops/scheduler/scheduler.py` | control plane |
| Placement and preemption rules | `gpuops/scheduler/placement.py` | control plane |
| Time estimates | `gpuops/scheduler/estimates.py` | control plane |
| Node agent | `gpuops/node_agent/agent.py`, `control_plane.py` | each GPU machine |
| Job executor | `gpuops/node_agent/executors/` | each GPU machine |
| Checkpoint helper for job authors | `gpuops_job/__init__.py` (no dependencies) | inside the job |

The shared models are in `gpuops/domain/jobs.py`: `JobSpec`, `Job`, `Placement`, `SchedulingConfig`, and the protocol between the control plane and the node agent (`Assignment`, `NodeOrders`, `JobStatusReport`). `GpuState` is in `gpuops/domain/fleet.py`.

## Job lifecycle

```
queued ──cycle──▶ assigned ──node reports running──▶ running ──▶ succeeded | failed
  │  ▲                                                 │
  │  └──── node reports checkpointed ◀── stopping ◀────┘  (preempted, or moved)
  └──▶ rejected (can never fit)          any active job ──cancel──▶ cancelled
```

- `submit(spec)` stores the job as `queued`. Nothing is placed until the next `cycle`.
- `cycle(gpus, vram_reserve_gb)` offers each queued job a GPU, highest `importance` first, then oldest. The caller passes `FleetState.gpu_states()`, which reports measured VRAM. The scheduler adds the VRAM committed to the jobs it has placed.
- **Cloud burst.** `Scheduler(..., could_rent=...)` takes a check that a cloud node could ever be rented for a job (`CloudBurst.could_hold` in `build_system`). A job that placement would `reject` but that could be rented for stays `queued` with a `cloud` placement instead. The `BurstPlanner` (see the actions and cloud doc) then proposes the rental, and a rejected rental cancels the job. Without `could_rent`, such a job is rejected.
- `orders(node_id)` is what a node agent pulls:
  - `start`: assigned jobs. `resume` is true when the job has checkpointed before.
  - `stop`: stopping jobs.
  - `kill`: cancelled jobs that are still on the node.
- `report(node_id, job_id, report)` applies what the node says:
  - `running` starts a new run and updates progress and checkpoints.
  - `checkpointed` sends the job back to `queued` and increments `resume_count`.
  - `succeeded` and `failed` end the job.
  - It raises `UnknownJob` if the job isn't placed on that node.
  - When a report says the job left its GPUs, the route also calls `FleetState.released(node_id)`. The node's last sample still counts that job's VRAM, so its measured use reads 0 until the node reports again.
- These three are the handlers for actions. Each raises `UnknownJob` for an unknown job, or `InvalidJobState` when the job's state doesn't allow the change:
  - `cancel(job_id)`: a queued job ends at once. A placed job becomes `cancelled`, and its node is told to kill it.
  - `move(job_id)`: a running checkpointable job stops at its next checkpoint and is placed again.
  - `set_importance(job_id, n)`: changes the job's importance. A value outside 0 to 5 raises `ValueError`.
- A cancelled job keeps its VRAM until its node reports that it has ended.

## Placement (`BestFitPlacement`)

`place(job, gpus, running, vram_reserve_gb, now)` returns a `Placement` with a decision and a reason:

| Decision | When |
|---|---|
| `run` | It fits now on `gpu_indices` of `node_id`. |
| `preempt` | It fits once the jobs in `preempt_job_ids` stop at their next checkpoint. |
| `queue` | It may fit later. |
| `reject` | No GPU it may use could hold it, even when empty. |
| `cloud` | Set by the scheduler, not by `place`: a `reject` for a job a cloud node could be rented for. |

Rules, as the code applies them:
- **Free VRAM** of a GPU is `total - reserve - max(measured, committed)`. A process outside GPUOps still counts, through `measured`.
- **Which GPUs it may use:**
  - Cloud GPUs only if `allow_cloud` is set.
  - Only GPUs at or under `max_cost_per_hour`, when the job sets one.
  - No offline GPU.
  - When `exclusive_gpu` is set, only a GPU with nothing committed to it.
- **Multi-GPU:** a job with `gpus > 1` needs that many GPUs on one node. Each GPU must have `estimated_vram_gb` free, because the estimate is per GPU.
- **Choice:** the fewest jobs stopped, then the cheapest, then the least VRAM left over (best fit). So a job that can run without stopping anything always does, and local GPUs (which cost 0) win over cloud ones.
- **Preemption.** A job may stop a running job only when all of these hold:
  - The victim is `checkpointable` and has lower importance.
  - Importance 5 stops any such job. Importance 0 jobs can always be stopped.
  - Otherwise, the victim is spared if any of these is true:
    - Its progress is at least `spare_if_progress_at_least`.
    - It has less than `spare_if_remaining_under_minutes` left, at the pace of its current run.
    - It resumed less than `resume_protection_minutes` ago.
  - Victims are taken least important first, then largest first, and only as many as needed.
- **While its victims checkpoint**, the waiting job holds the VRAM they will free. No less important job takes that room, and neither do the victims when they come back to the queue.

## Estimates (`estimates.py`)

The job views and placement both use these:
- `remaining_s(job, now)` is the time left at the pace of the current run: progress made since it started or resumed (`progress - progress_at_start`), over the time since. It is `None` until the run has made progress.
- `next_checkpoint_in_s(job, now)` counts from the last checkpoint, or from the start of the run. It uses the average gap between this run's checkpoints, or the spec's `checkpoint_every_minutes` until there are two. It is `None` for a job that isn't running, can't checkpoint, or has no hint.

## Node agent

`NodeAgent(node_id, source, executor, control).step()` is one poll, and a timer calls it. In order, it:
1. Pushes a telemetry sample. A sample that can't be read (`TelemetryUnavailable`) or sent is skipped, so the job reporting still happens.
2. Reports every job it runs. A job that has ended is reported once, then forgotten. A job's status is read once per report, so the status it reports is the one it acts on.
3. Starts each new assignment. If `JobStartFailed` is raised, it reports the job `failed` with the error in `log_tail`.
4. Passes each stop request to the job, once.
5. Carries out each kill, once, and reports the job `failed`. That includes a job it never started.

If the control plane answers a job's report with 404 (`JobNotPlaced`), the agent kills that job and forgets it. Any other control-plane error raises `ControlPlaneUnavailable` out of `step()`, so the caller can back off. `HttpControlPlane(client, token)` talks to the `/api/telemetry` and `/api/nodes/{id}/...` routes, and the timeouts come from the `httpx.Client` you pass in.

### `JobExecutor` contract (`SubprocessExecutor`)

- `start(assignment)`:
  - Runs the command **in the node agent's working directory**, so relative paths work.
  - Sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to the assigned GPUs, so they are numbered as NVML numbers them.
  - Sets the three `gpuops_job` environment variables.
  - Gives every run of the same job id the same resume folder. Before each start, it deletes the previous run's stop file and state file.
- `status` returns `running`, `succeeded` (exit code 0), `checkpointed` (exit code 75) or `failed` (anything else).
- `progress` reads the job's state file.
- `logs(tail)` reads only the last 256 KB of the output (stdout and stderr together).
- `request_stop` creates the stop file.
- `kill` stops the process now.

Each job's files live under `work_dir/<job_id>/`: `output.log`, `stop`, `state.json` and `resume/`.

## For job authors: `gpuops_job`

```python
from gpuops_job import checkpoint, resume_dir

start = load(resume_dir() / "last.pt") if (resume_dir() / "last.pt").exists() else 0
for epoch in range(start, n_epochs):
    train_one_epoch()
    checkpoint(save_and_stop=lambda: save(resume_dir() / "last.pt"), progress=(epoch + 1) / n_epochs)
```

- Call `checkpoint()` at every point where the job could stop safely, and mark the job `checkpointable: true` with a `checkpoint_every_minutes` hint.
- Each call to `checkpoint()` records the progress and the time. If a stop was requested, it calls `save_and_stop` and exits with code 75.
- `progress` must be cumulative over all runs, from 0 to 1.
- `resume_dir()` is the same folder on every run. Load from it at start-up.
- Outside GPUOps, the script still runs on its own: `checkpoint()` does nothing, and `resume_dir()` is `./checkpoints`.
- A failed state write never crashes the job, and an unreadable state file reads as empty. This matters on Windows, which locks files.
- A job that never calls `checkpoint()` is never stopped for another job. It is waited for, unless it is cancelled.

## Configuration

- **`vram_reserve_gb`**, from `fleet.yaml` under `defaults`, is kept free on every GPU. `cycle()` takes it as an argument.
- **`SchedulingConfig`** holds `spare_if_progress_at_least` (default 0.8), `spare_if_remaining_under_minutes` (default 60) and `resume_protection_minutes` (default 10). `build_system(scheduling=...)` accepts it, but no config.yaml loader exists yet, so the defaults apply.
- **GPU sizes, node kinds and costs** come from `fleet.yaml`, through `FleetState.gpu_states()`. There are no GPU numbers in the code.

## How to test

```
uv run pytest tests/modules/test_placement.py tests/modules/test_scheduler.py tests/modules/test_estimates.py \
  tests/modules/test_node_agent.py tests/modules/test_control_plane.py tests/modules/test_executors.py \
  tests/modules/test_job_helper.py
uv run pytest tests/e2e/test_scheduling.py tests/e2e/test_preemption.py
```

- The module tests run on fakes from `tests/fakes.py`: `InMemoryJobStore`, `FakeClock`, `FakeExecutor`, `FakeControlPlane` and `ListSource`.
- `test_executors.py` is the exception. It runs real child processes, which takes about a second.

## Known limits

- **No node agent main loop.** Nothing runs `NodeAgent.step()` on a timer with backoff yet, and there is no command to start a node agent.
- **No lock.** The scheduler isn't synchronised, and `build_system` doesn't serialise it either: API requests (submit, reports, actions) run on FastAPI's threads while the tick runs `cycle()`. Two calls that overlap can overwrite each other's change to a job.
- **A rented node isn't tied to its job.** Once a cloud node comes online, the job waiting for it is placed by the normal cycle, on whatever GPU fits best.
- **Waits can last forever:**
  - An `exclusive_gpu` job can never preempt.
  - Nothing times out a victim that never reaches its checkpoint, so its preemptor waits.
- **No recovery after a node agent restart.** Its running jobs are forgotten, and the control plane still shows them as running.
- **Clock skew.** `checkpoint_at` comes from the job machine's clock, while `started_at` comes from the control plane's clock.
