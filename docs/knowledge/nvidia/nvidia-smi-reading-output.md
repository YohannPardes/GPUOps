---
title: "nvidia-smi: reading the default output and the -q report"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized in our own words with a link"
retrieved: 2026-12-19
---

# nvidia-smi: reading the default output and the -q report

`nvidia-smi` (NVIDIA System Management Interface) ships with the NVIDIA driver on Linux and Windows. It is built on NVML, the same library GPUOps reads on the `workstation` node. NVIDIA notes that nvidia-smi's text output is not guaranteed to stay backwards compatible, while NVML and its Python bindings are, so scripts should prefer NVML or `--query-gpu` CSV output. This page summarizes the nvidia-smi manual page shipped with driver 620.73.04.

## The default table, column by column

A typical default output on a data center GPU looks like this (example from an A100 80GB PCIe, driver 550.90.12):

```
| NVIDIA-SMI 550.90.12              Driver Version: 550.90.12      CUDA Version: 12.4     |
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|   0  NVIDIA A100 80GB PCIe          Off |   00000000:01:00.0 Off |                    0 |
| N/A   32C    P0             69W /  300W |     437MiB /  81920MiB |    100%      Default |
|                                         |                        |             Disabled |
```

- **Driver Version**: the kernel-mode driver version (newer man pages call it KMD Version).
- **CUDA Version**: the highest CUDA version this driver supports (the CUDA "user mode driver" version). It is *not* necessarily the CUDA toolkit installed, nor the CUDA version PyTorch was built with.
- **Persistence-M**: persistence mode On/Off (Linux only; keeps the driver loaded with no clients).
- **Bus-Id**: PCI address `domain:bus:device.function`. Stable across reboots, unlike the index.
- **Disp.A**: whether a display is initialized on the GPU.
- **Volatile Uncorr. ECC**: uncorrectable ECC errors since the last driver load or reset. Should be 0; `N/A` when ECC is not supported or disabled (common on GeForce cards).
- **Fan**: intended fan speed as a percent of maximum; `N/A` on passively cooled data center cards.
- **Temp**: GPU core temperature in °C.
- **Perf**: performance state, P0 (maximum performance) to P12 (minimum). Idle GPUs usually sit in a higher-numbered, lower-power state.
- **Pwr:Usage/Cap**: current power draw / enforced power limit in watts.
- **Memory-Usage**: framebuffer memory used / total. Includes memory cached by PyTorch's allocator and the CUDA context, so it is higher than `torch.cuda.memory_allocated()`.
- **GPU-Util**: percent of time in the last sample period during which at least one kernel was running. It does **not** measure how many SMs were busy: a kernel that occupies 1 of 108 SMs can show 100%.
- **Compute M.**: compute mode: Default (many processes), Exclusive Process (one context), or Prohibited.
- **MIG M.**: Multi-Instance GPU mode, Enabled/Disabled/N/A.

The process table at the bottom lists PID, type (`C` compute, `G` graphics, `M` MPS, `C+G` both) and per-process GPU memory. Per-process memory is not available on Windows under the WDDM driver model.

## The full report: nvidia-smi -q

`nvidia-smi -q` prints every attribute per GPU. `-d` limits it to sections, which can be combined with commas:

```bash
nvidia-smi -q -d MEMORY,UTILIZATION,ECC,TEMPERATURE,POWER,CLOCK,PERFORMANCE
nvidia-smi -q -d ROW_REMAPPER      # remapped rows (Ampere and newer)
nvidia-smi -q -d PAGE_RETIREMENT   # retired pages (older GPUs)
nvidia-smi -q -d SUPPORTED_CLOCKS
```

For POWER, UTILIZATION and CLOCK, `-q -d` also returns sampled max, min and average values.

Key sections of the `-q` report:
- **FB Memory Usage**: Total, Reserved (by the driver), Used, Free. Enabling ECC lowers Total by several percent.
- **Utilization**: GPU and Memory percentages (time-based; the sample period is between 1/6 s and 1 s depending on the product). High readings right after driver load with ECC on come from ECC memory scrubbing.
- **Performance / Clocks Event Reasons**: why clocks are reduced (see the throttling page).
- **Temperature**: current, slowdown, shutdown and max operating temperatures (see the thermals page).
- **GPU Power Readings**: average draw (last second, Ampere except GA100 and newer), instantaneous draw, current/requested/default power limit, min and max settable limit.
- **ECC Errors, Page Retirement, Row Remapper**: memory health (see the ECC page).
- **GPU Recovery Action**: what to do after a fault: None, Reset, Reboot, Drain P2P, Drain and Reset, Bus Reset, System Reboot.

## nvidia-smi return codes

Useful when a monitoring script calls nvidia-smi: 0 success; 2 invalid argument; 3 operation not available on this device; 4 no permission; 6 object not found; 8 external power cables not properly attached; 9 NVIDIA driver not loaded; 10 interrupt issue with a GPU; 12 NVML library not found; 13 NVML function not implemented; 14 infoROM corrupted; 15 the GPU has fallen off the bus or is otherwise inaccessible; 255 other or internal driver error.

## Sources

- nvidia-smi manual page, driver 620.73.04 (Ubuntu package nvidia-utils-620): https://docs.nvidia.com/deploy/nvidia-smi/index.html
- Example output and GPU-Util caveat: ML Engineering book (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
