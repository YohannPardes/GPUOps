---
title: "GPU throttling: clocks event reasons (SW power cap, HW slowdown, thermal slowdown, power brake)"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvml-api/index.html
license: "NVIDIA copyright; summarized in our own words with a link"
retrieved: 2026-12-19
---

# GPU throttling: clocks event reasons

NVIDIA GPUs lower their clocks when a limit is reached. The driver reports *why* as a bitmask of "clocks event reasons" (formerly "clocks throttle reasons"). NVML returns it from `nvmlDeviceGetCurrentClocksEventReasons()`; nvidia-smi shows it under `nvidia-smi -q -d PERFORMANCE` and in the `clocks_event_reasons.*` query fields. If every reason is "Not Active", the clocks are as high as they can go.

## The reasons, one by one

| Reason | NVML bit | What it means | Typical action |
| :-- | :-- | :-- | :-- |
| GPU Idle | 0x1 | Nothing is running; clocks drop to idle. | None. Deprecated field. |
| Applications Clocks Setting | 0x2 | Clocks limited by an applications-clocks setting. | Deprecated; check `-ac`/`-lgc` settings. |
| **SW Power Cap** | 0x4 | The power management algorithm lowers clocks because the GPU would exceed its current power limit. | Expected under heavy load at the limit. Check whether the limit was lowered (`nvidia-smi -q -d POWER`, compare with Default Power Limit). |
| **HW Slowdown** | 0x8 | Hardware slowdown cuts core clocks by a factor of 2 or more. Active if HW Thermal Slowdown or HW Power Brake is active; NVML also lists too-high power draw triggering fast protection. | Treat as serious: check temperature, power supply and cables. |
| Sync Boost | 0x10 | GPU is in a sync boost group and held to the slowest member's clock. | Look at the other GPUs' reasons. |
| **SW Thermal Slowdown** | 0x20 | Clocks reduced to keep GPU temperature (or memory temperature) below its max operating temperature. | Improve cooling/airflow; check fan, dust, case, ambient temperature. |
| **HW Thermal Slowdown** | 0x40 | Hardware cuts clocks by 2x or more because temperature is too high. | Cooling problem: heatsink seating, fans, blocked airflow. |
| **HW Power Brake Slowdown** | 0x80 | An external power brake signal was asserted (for example by the system power supply). | Power delivery problem: PSU capacity, cables, server power policy. |
| Display Clock Setting | 0x100 | Limited by display clocks (Volta only). | Rare. |
| Board Limit | 0x200 | The board's operating limit policy is limiting clocks. | Check board-level limits. |
| Reliability | 0x400 | The reliability policy is limiting clocks. | Check for other health issues. |

nvidia-smi also keeps **counters** (microseconds) of how long SW power capping, sync boost, SW thermal slowdown, HW thermal slowdown and HW power braking were active: `--query-gpu=clocks_event_reasons_counters.sw_power_cap,...`. A counter that keeps growing tells you the reason is recurring, not a one-off blip.

## Power cap vs thermal: how to tell

- **SW power cap** with normal temperature: the GPU is at its power limit. This is the normal state of a GPU running a large matmul: in measurements on 8x H200 and 8x B200 nodes, every GPU was held by its power cap for a 10-minute matmul run, the thermal flags never fired, and the GPUs stayed 11-26 °C below their slowdown temperature.
- **SW thermal slowdown** or **HW thermal slowdown**: temperature reached the limit. The GPU is too hot; one hot GPU becomes a straggler for a multi-GPU job.
- **HW slowdown / power brake** without high temperature: suspect the power supply or cabling. On consumer cards, use one independent PCIe power cable per 8-pin socket rather than one cable with a pigtail split.

Watch them live:

```bash
nvidia-smi --query-gpu=index,power.draw,temperature.gpu,temperature.gpu.tlimit,clocks.sm,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_slowdown --format=csv -l 1
```

## Reading the bitmask in code

```python
import pynvml as nv  # pip install nvidia-ml-py

nv.nvmlInit()
h = nv.nvmlDeviceGetHandleByIndex(0)
mask = nv.nvmlDeviceGetCurrentClocksEventReasons(h)
if mask & 0x4:
    print("SW power cap")
if mask & 0x8:
    print("HW slowdown")
if mask & 0x20:
    print("SW thermal slowdown")
if mask & 0x40:
    print("HW thermal slowdown")
if mask & 0x80:
    print("HW power brake")
```

Older code calls `nvmlDeviceGetCurrentClocksThrottleReasons()`, which is deprecated in favour of the "clocks event reasons" name.

## Sources

- NVML header `nvml.h` (clocks event reason definitions), as vendored in NVIDIA/go-nvml: https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
- nvidia-smi manual page, "Clocks Event Reasons" and counters, driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- ML Engineering book (CC BY-SA 4.0), measured power-cap vs thermal example and power cabling: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
