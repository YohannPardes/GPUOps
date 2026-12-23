# The live demo

One real machine, the workstation with its RTX 5090, and two simulated ones, so the audience sees a fleet. What is real
and what isn't:

| | `workstation` | `lab-1`, `lab-2` |
|---|---|---|
| Telemetry | Real, read through NVML | Made up from `simulated.yaml`; it reacts to whether a job runs |
| Jobs | Real, on the GPU | Real processes on this PC's CPU. `segmentation-train` only prints a training log |
| Scheduling, rules, agent, approvals | Real | Real: the control plane isn't told that these machines are simulated |

The cloud provider is simulated too. The demo has its own database (`var/demo.db`) and Qdrant collection
(`gpuops-demo`), so it never touches the real ones.

| File | What it holds |
|---|---|
| `fleet.yaml`, `config.yaml` | The demo's fleet, and how its control plane runs |
| `simulated.yaml` | What each simulated machine's telemetry shows during a job |
| `rules.yaml` | One condition, as a plain alert and as an investigation, so the two can be compared |
| `jobs.yaml` | The jobs, where each one runs, and what is really wrong with it (never sent to the control plane) |

## Start

Docker (Qdrant) and Ollama must be running, and `.env` filled in. `DEMO_PYTHON` is a Python that has a CUDA build of
torch: the jobs use it, GPUOps doesn't. In PowerShell, from the repository's folder:

```powershell
uv sync --group node
uv run python -m demo reset
uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config demo/config.yaml

# terminal 1: the control plane
uv run --env-file .env python -m gpuops.main --config demo/config.yaml
# terminal 2: the workstation's node agent
uv run --env-file .env python -m gpuops.node_agent.main --node workstation --fleet demo/fleet.yaml --control-plane http://127.0.0.1:8000
# terminal 3: the two simulated machines
uv run --env-file .env python -m demo machines
# terminal 4: the presenter's
$env:DEMO_PYTHON = "C:\path\to\env\python.exe"
uv run python -m demo run photo-classifier segmentation-train speech-finetune
uv run python -m demo report
```

Reset between rehearsals, with the control plane stopped: otherwise a repeated problem is skipped as a duplicate, or
the agent finds the last rehearsal's report and cites it.
