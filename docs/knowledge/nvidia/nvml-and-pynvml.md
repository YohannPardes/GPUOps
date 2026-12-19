---
title: "NVML and pynvml (nvidia-ml-py): what NVIDIA's management library reports and how to read it from Python"
kind: documentation
source: nvidia
url: https://pypi.org/project/nvidia-ml-py/
license: "nvidia-ml-py is BSD-licensed; NVML header semantics are NVIDIA copyright, summarized in our own words with links"
retrieved: 2026-12-19
---

# NVML and pynvml (nvidia-ml-py)

NVML (NVIDIA Management Library) is the C library behind `nvidia-smi`. It ships with the driver (`libnvidia-ml.so` on Linux, `nvml.dll` on Windows) and is what GPUOps reads on the `workstation` node (Windows 11, RTX 5090). NVIDIA recommends NVML or its Python bindings for tools that must keep working across driver releases, because nvidia-smi's text output may change.

## Which Python package

- Install **`nvidia-ml-py`** (`pip install nvidia-ml-py`), NVIDIA's official bindings (BSD license). The module is imported as `pynvml`. Version 13.620.70 was current at retrieval.
- The separate PyPI project named **`pynvml`** is deprecated: it now only provides unofficial `pynvml_utils` helpers and itself depends on `nvidia-ml-py`.
- The bindings raise `pynvml.NVMLError` instead of returning error codes, return C output parameters as Python return values, and map C structs to Python objects.

## What NVML reports

| Area | NVML call (Python name) | Notes |
| :-- | :-- | :-- |
| Memory | `nvmlDeviceGetMemoryInfo(h)` | total/free/used bytes; `version=2` adds reserved. ECC on lowers total. Under Windows WDDM most device memory is managed by Windows. |
| Utilization | `nvmlDeviceGetUtilizationRates(h)` | `.gpu` = % of time over the last sample period during which one or more kernels was executing; `.memory` = % of time device memory was being read or written. Not supported on MIG-enabled GPUs. |
| Temperature | `nvmlDeviceGetTemperature(h, NVML_TEMPERATURE_GPU)` | °C. Deprecated in NVML 13 in favour of `nvmlDeviceGetTemperatureV`. Thresholds via `nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN)` etc. |
| Power | `nvmlDeviceGetPowerUsage(h)` | milliwatts; 1-second average on Ampere (except GA100) and newer, instantaneous on older. |
| Power limit | `nvmlDeviceGetEnforcedPowerLimit(h)`, `nvmlDeviceGetPowerManagementLimitConstraints(h)` | milliwatts; enforced limit after all limiters, and the settable min/max. |
| Energy | `nvmlDeviceGetTotalEnergyConsumption(h)` | millijoules since the driver was last reloaded. |
| Clocks | `nvmlDeviceGetClockInfo(h, NVML_CLOCK_SM)`, `NVML_CLOCK_MEM` | MHz. |
| P-state | `nvmlDeviceGetPerformanceState(h)` | 0 = P0, maximum performance; 15 = minimum. |
| Throttling | `nvmlDeviceGetCurrentClocksEventReasons(h)` | bitmask; see the throttling page. |
| ECC | `nvmlDeviceGetTotalEccErrors(h, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_VOLATILE_ECC)` | volatile = since driver load; aggregate = lifetime. |
| Row remapping | `nvmlDeviceGetRemappedRows(h)` | (correctable, uncorrectable, pending, failure) on Ampere and newer. |
| Processes | `nvmlDeviceGetComputeRunningProcesses(h)` | PIDs and used GPU memory (memory not available under Windows WDDM). |
| Identity | `nvmlDeviceGetName`, `nvmlDeviceGetUUID`, `nvmlDeviceGetCudaComputeCapability` | |
| Driver/CUDA | `nvmlSystemGetDriverVersion()`, `nvmlSystemGetCudaDriverVersion()` | the latter returns an integer identifier of the installed CUDA driver version (the CUDA version shown by nvidia-smi). |
| Xid events | `nvmlEventSetCreate`, `nvmlDeviceRegisterEvents(h, nvmlEventTypeXidCriticalError, s)`, `nvmlEventSetWait(s, timeout_ms)` | event data carries the Xid number. |

Many calls return `NVML_ERROR_NOT_SUPPORTED` on some products (for example ECC on GeForce cards, fan speed on passively cooled cards). Almost all can return `NVML_ERROR_GPU_IS_LOST`: "the target GPU has fallen off the bus or is otherwise inaccessible" (see the Xid page, Xid 79).

## Sampling semantics: what "utilization" really is

GPU utilization is a **time fraction**, not a compute fraction. The sample period is between 1/6 s and 1 s depending on the product. A process that keeps one small kernel running on one SM shows 100%. Use it to answer "is the GPU idle?" (low utilization during training often means the GPU waits on data loading or the CPU; see the DataLoader page), not "is the GPU saturated?". For saturation, DCGM profiling metrics such as SM occupancy and Tensor pipe activity are needed. NVML also notes that utilization reads high right after driver initialization when ECC is on, because of ECC memory scrubbing.

## Minimal monitoring loop

```python
import time
import pynvml as nv

nv.nvmlInit()
try:
    print("driver", nv.nvmlSystemGetDriverVersion(), "cuda", nv.nvmlSystemGetCudaDriverVersion())
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        util = nv.nvmlDeviceGetUtilizationRates(h)
        print(
            i,
            nv.nvmlDeviceGetName(h),
            f"mem {mem.used / 2**30:.1f}/{mem.total / 2**30:.1f} GiB",
            f"util {util.gpu}%",
            f"temp {nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)}C",
            f"power {nv.nvmlDeviceGetPowerUsage(h) / 1000:.0f}/{nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000:.0f} W",
            f"reasons 0x{nv.nvmlDeviceGetCurrentClocksEventReasons(h):x}",
        )
except nv.NVMLError as err:
    if err.value == nv.NVML_ERROR_GPU_IS_LOST:
        print("GPU fell off the bus")
    raise
finally:
    nv.nvmlShutdown()
```

## Sources

- nvidia-ml-py on PyPI (README, version, license): https://pypi.org/project/nvidia-ml-py/
- Deprecation note of the `pynvml` project: https://pypi.org/project/pynvml/
- NVML header `nvml.h` with API documentation, vendored in NVIDIA/go-nvml: https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
- NVML API reference (official): https://docs.nvidia.com/deploy/nvml-api/index.html
- nvidia-smi manual page (Utilization sample period), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
