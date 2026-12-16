# Telemetry sources

How a node's GPU and host measurements are read. The node agent calls a source once per poll and pushes each
`TelemetryBatch` to the control plane (`POST /api/telemetry`).

Code: `gpuops/node_agent/sources/`, the factory `telemetry_source` in `gpuops/container.py`, and fleet.yaml loading
in `gpuops/fleet/config.py`. Models: `gpuops/domain/telemetry.py` and `gpuops/domain/fleet.py`.

## Public interface

```python
class TelemetrySource(ABC):
    def sample(self) -> TelemetryBatch | None: ...
    def close(self) -> None: ...

class TelemetryUnavailable(Exception): ...   # the node couldn't be read this tick; the message says why

def telemetry_source(node: NodeConfig, clock: Callable[[], datetime]) -> TelemetrySource  # gpuops/container.py
def load_fleet(path: Path) -> FleetConfig                                                  # gpuops/fleet/config.py
```

| Source | `source:` in fleet.yaml | Reads | Needs |
|---|---|---|---|
| `NvmlSource(node_id, clock, nvml=None, psutil=None)` | `nvml` | NVML and psutil on the machine the agent runs on | the `node` dependency group (`nvidia-ml-py`, `psutil`) and an NVIDIA driver |
| `SshSource(node_id, clock, run_remote)` with `ssh_runner(ssh)` | `ssh` | `nvidia-smi`, `free` and `/proc/stat` on a Linux machine, through the system `ssh` client | key-based SSH (`BatchMode=yes`, no password prompt) |
| `ReplaySource(path, node_id)` | `replay` | a JSONL file, one `TelemetryBatch` per line | nothing |

A batch holds, per GPU: index, UUID, utilization, memory utilization, VRAM used and total (MB), temperature, power
(W), SM and memory clocks, fan, throttle reasons, driver version and CUDA version. It also holds host CPU % and
RAM, and the compute processes on each GPU (pid, name, GPU index, VRAM used).

## Contracts

The whole contract suite runs on every source (`tests/modules/test_telemetry_sources.py`):

- A sample is one tick of its own node. `node_id` is the node it was built for, GPU indices are unique, VRAM used
  is at most VRAM total, and every process points at a GPU in the same batch.
- Sampling again gives another tick. NVML and SSH never return None. A replay returns None at the end of its
  file and keeps returning None.
- Closing twice is harmless.

What each source adds:

- **NVML.** GPUs are indexed in NVML order. Watts come from NVML's milliwatts, and the CUDA version comes from
  NVML's integer code (12080 is "12.8"). A missing fan reads as `None`. Under Windows WDDM, a process's VRAM is
  `None`. If opening the GPUs fails after `nvmlInit`, NVML is shut down before the error is raised. The driver and
  CUDA versions are read once, at start.
- **SSH.** Values nvidia-smi prints as `[N/A]` read as `None`, except power, which reads as 0. Throttle reasons
  use the same names as NVML: `hw_slowdown`, `sw_thermal_slowdown` and `sw_power_cap`. Process names may contain
  commas. A process on a GPU the GPU query didn't list is skipped. CPU % is the busy share of `/proc/stat`
  jiffies since the previous poll. On the first poll, and after the node reboots, it is the share since boot.
  Unexpected output, such as an nvidia-smi error, raises `TelemetryUnavailable` with the node's own text.
- **ssh_runner.** It reuses one connection per node (`ControlMaster=auto`, kept 60 s, not used on Windows). It
  gives up after a 5 s connect timeout or 10 s in total. An ssh failure (exit 255) or a timeout raises
  `TelemetryUnavailable` with ssh's reason.
- **Replay.** Batches come in file order. Blank lines are skipped, and the file is read line by line. Every batch
  is reported as the replaying node, whatever node it was recorded on.

All sources stamp `collected_at` with the node's clock, or with the recorded time for a replay. The control plane
replaces it with its own arrival time when it stores the batch (`FleetState.accept`), so node clock drift and old
recordings don't affect heartbeats.

## fleet.yaml settings

```yaml
nodes:
  - id: workstation
    kind: local
    source: nvml              # nvml | ssh | replay
    os: windows               # windows | linux (default linux)
    enabled: true             # default true; a disabled node may not report
    gpus:
      - {index: 0, model: rtx-5090}
  - id: lab-server
    kind: local
    source: ssh
    ssh: {host: 10.0.0.12, user: gpuops, key_file: ~/.ssh/gpuops, port: 22}   # port defaults to 22
    gpus: [...]
  - id: demo
    kind: local
    source: replay
    replay_file: replays/demo.jsonl   # relative paths are read next to fleet.yaml
    gpus: [...]
```

`load_fleet` raises `pydantic.ValidationError`, and the control plane refuses to start, in these cases:

- duplicate node ids, or duplicate GPU indices within a node
- a GPU model missing from `gpu_models` (this covers nodes, `allowed_models` and `offers`)
- `source: ssh` without `ssh` settings, or on an `os: windows` node
- `source: replay` without `replay_file`

## Testing

```bash
uv run pytest tests/modules/test_telemetry_sources.py tests/modules/test_fleet_config.py
```

- Replay, SSH (with canned command output) and NVML (over `FakeNvml` and `FakePsutil` from `tests/fakes.py`) run
  the contract suite everywhere, with no GPU and no network.
- The `ssh_runner` tests put a stand-in `ssh` shell script on `PATH`. They are skipped on Windows.
- `ListSource` in `tests/fakes.py` is the source other modules' tests use.
- The real NVML source runs under the opt-in `hardware` marker, on a machine with an NVIDIA GPU:

  ```bash
  uv sync --group node
  uv run pytest -m hardware tests/modules/test_telemetry_sources.py
  ```

## Known limits

- NVML and SSH report every GPU on the machine. The control plane refuses a batch that has a GPU index not declared
  for that node (`FleetState.accept` raises `UnknownNode`). Declare all of a machine's GPUs in fleet.yaml.
- GPU indices follow NVML / PCI bus order. The subprocess executor sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so a job
  sees the same numbering. Any other executor must do the same.
- The SSH source needs a Linux node with `nvidia-smi`, `free` and `/proc/stat`. A Windows GPU machine runs its own
  node agent with `source: nvml`.
- Only compute processes are listed. Graphics-only processes are not.
- The node agent's `step()` does not catch `TelemetryUnavailable` yet, so a failed sample also skips that poll's
  job reports and orders.
- No real SSH node is tested automatically. The SSH command is checked against canned output only.
