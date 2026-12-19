---
title: "nvidia-smi: --query-gpu CSV queries, loops, dmon and pmon monitoring"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized in our own words with a link"
retrieved: 2026-12-19
---

# nvidia-smi: --query-gpu CSV queries, loops, dmon and pmon monitoring

For scripts and logs, use nvidia-smi's selective queries (stable CSV) instead of parsing the default table. Summary based on the nvidia-smi manual page of driver 620.73.04.

## --query-gpu and --format=csv

```bash
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id --format=csv
nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,pstate --format=csv,noheader,nounits -l 1
```

- `--format=csv` is mandatory; add `noheader` to skip the header line and `nounits` to drop units such as `MiB` and `W`.
- `nvidia-smi --help-query-gpu` lists every field with a description. Field names change between driver releases, so check that list on your driver.
- Other selective queries: `--query-compute-apps` (running compute processes and their memory), `--query-supported-clocks`, `--query-retired-pages`, `--query-remapped-rows`, `--query-accounted-apps`. Each has a `--help-query-...` counterpart.
- `-i` selects one GPU by index, UUID, PCI bus ID or serial. NVIDIA recommends UUID or PCI bus ID for consistency, because index order is not guaranteed to be the same across reboots.
- `-f FILE` writes to a file (overwriting it).

Useful field groups:
- Throttling: `clocks_event_reasons.active`, `clocks_event_reasons.sw_power_cap`, `clocks_event_reasons.hw_slowdown`, `clocks_event_reasons.sw_thermal_slowdown`, `clocks_event_reasons.hw_thermal_slowdown`, `clocks_event_reasons.hw_power_brake_slowdown`, and the time counters `clocks_event_reasons_counters.*` (microseconds). Older drivers called these `clocks_throttle_reasons.*`; the man page records the rename from "Clock Throttle Reasons" to "Clock Event Reasons".
- Thermal margin: `temperature.gpu`, `temperature.gpu.tlimit` (degrees below the maximum operating temperature), `temperature.memory` where supported.
- Clocks: `clocks.sm`, `clocks.mem`, `clocks.max.sm`.
- Health: `ecc.mode.current`, `ecc.errors.uncorrected.volatile.total`, `remapped_rows.pending`, `remapped_rows.failure`.
- Identity: `driver_version`, `compute_cap`, `vbios_version`, `pcie.link.gen.current`, `pcie.link.width.current`, `driver_model.current` (Windows).

Example: find out which limit is holding a GPU back while a job runs:

```bash
nvidia-smi --query-gpu=temperature.gpu,temperature.gpu.tlimit,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown --format=csv -l 1
```

## Looping: -l and -lms

`-l SEC` repeats the query every SEC seconds (5 s if no value is given) until Ctrl+C; `-lms MS` does the same in milliseconds. On Linux, ECC and Xid error events are printed during the sleep between queries (unless XML output is used).

## nvidia-smi dmon: one line per GPU per interval

`nvidia-smi dmon` prints compact per-GPU metrics once a second, for up to 16 GPUs.

```bash
nvidia-smi dmon -s pucvmet -d 5 -c 12   # 12 samples, every 5 s
nvidia-smi dmon -i 0                    # one GPU
```

`-s` metric groups:
- `p` power (W) and GPU/memory temperature (°C)
- `u` utilization: SM, memory, encoder, decoder, JPEG, OFA (%)
- `c` processor and memory clocks (MHz)
- `v` power violations (%) and thermal violations (flag)
- `m` framebuffer and BAR1 memory used (MB)
- `e` aggregated single/double-bit ECC errors and PCIe replay errors
- `t` PCIe Rx/Tx throughput (MB/s)

`-d` is the interval in seconds and `-c` the number of samples. On Hopper and newer, `nvidia-smi dmon -s c --gpm-metrics 5 -d 1` adds GPU Performance Monitoring "Tensor Activity" (`mmaact`, %), a better measure of Tensor Core use than GPU-Util.

## nvidia-smi pmon: per-process monitoring

`nvidia-smi pmon` prints one line per process per GPU every monitoring cycle (up to 16 GPUs), which tells you which job is using a shared GPU. Metric groups for `-s`: `u` per-process utilization (SM, memory, encoder, decoder, JPEG, OFA, averaged since the last cycle) and `m` per-process framebuffer memory (MB). `-d` sets the interval (1 to 10 s), `-c` the number of samples, `-o T` or `-o D` prepends the time or date.

## Other handy commands

```bash
nvidia-smi -L                  # list GPUs with UUIDs
nvidia-smi topo -m             # GPU/NIC interconnect matrix
nvidia-smi nvlink --status     # NVLink link speeds
nvidia-smi -q -d PERFORMANCE   # clocks event reasons, Active/Not Active
```

## GPU-Util is not "how busy the GPU is"

`utilization.gpu` is the percent of time over the sample period during which one or more kernels was executing. One tiny kernel spinning on a single SM reads 100%. To measure real saturation (SM occupancy, Tensor Core activity) use DCGM profiling metrics (for example `DCGM_FI_PROF_SM_OCCUPANCY`, `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` via `dcgm-exporter`, data center GPUs only) or Nsight Systems.

## Sources

- nvidia-smi manual page, driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- ML Engineering book (CC BY-SA 4.0): GPU-Util caveat, dcgm-exporter metrics, query examples: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
- ML Engineering book, performance chapter (`dmon --gpm-metrics`): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
