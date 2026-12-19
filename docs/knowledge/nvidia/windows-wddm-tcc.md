---
title: "NVIDIA GPUs on Windows: WDDM vs TCC vs MCDM driver models, and what changes for monitoring"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized in our own words with a link"
retrieved: 2026-12-19
---

# NVIDIA GPUs on Windows: WDDM vs TCC vs MCDM

The GPUOps `workstation` node runs Windows 11 with a GeForce RTX 5090 and reads telemetry through NVML. Windows has several NVIDIA driver models, and the one in use changes what NVML and nvidia-smi can report.

## The driver models

- **WDDM** (Windows Display Driver Model): the standard model for GPUs that drive displays. Windows itself manages most device memory. NVIDIA describes WDDM as designed for graphics and not recommended for compute.
- **TCC** (Tesla Compute Cluster): compute-only model; NVIDIA states kernel launch times are quicker with TCC. A GPU in TCC mode cannot drive a display.
- **MCDM** (Microsoft Compute Driver Model): a third model listed by current drivers for compute use.

Linux has only one driver model; nvidia-smi always shows "N/A" there.

Check and change (administrator prompt):

```powershell
nvidia-smi -q | findstr /C:"Driver Model" /C:"Current" /C:"Pending"
nvidia-smi --query-gpu=name,driver_model.current --format=csv
nvidia-smi -i 0 -dm TCC     # fails if a display is attached
nvidia-smi -i 0 -fdm TCC    # force, even with a display attached
nvidia-smi -i 0 -dm WDDM    # back to WDDM
```

The change triggers a driver restart of all GPUs (or applies at the next reboot with `--no-driver-restart`, or if the restart fails). Not every product offers TCC: it is mainly a feature of professional and data center GPUs, and GeForce cards normally run WDDM (our understanding, not stated in the nvidia-smi manual; if `-dm` is refused, the card does not support that mode).

## What changes for monitoring under WDDM

- **Per-process GPU memory is not available**: nvidia-smi's process list and `nvmlDeviceGetComputeRunningProcesses` cannot give per-process "used GPU memory" under WDDM, because the Windows kernel-mode driver, not the NVIDIA driver, manages the memory. Device-level used/free memory is still reported.
- **Device memory accounting**: under WDDM most device memory is allocated and managed by Windows at startup, so "used" memory can include memory Windows reserved (the desktop compositor, browsers and games also use the GPU on a workstation). Under Linux and TCC, used memory is the sum of memory allocated by all active channels on the device.
- **Persistence mode** (`-pm`) is a Linux-only setting.
- **Volatile ECC counters** reset once per boot on Windows.
- **GPU reset** (`nvidia-smi -r`) on Windows is implemented as a driver restart of the selected GPU(s): the device is disabled and re-enabled. It needs administrator rights and no running applications on the GPU.

## Practical consequences for jobs on a Windows workstation

- Leave headroom: the desktop session uses part of the VRAM, so a model that fits exactly into 32 GB on a headless Linux server may not fit on the same card driving a Windows desktop. GPUOps keeps `vram_reserve_gb` free for this kind of reason.
- To attribute VRAM to a job on Windows, use PyTorch's own counters inside the job (`torch.cuda.memory_reserved()`, `memory_allocated()`) rather than nvidia-smi's per-process column.
- WSL2 and Docker Desktop on Windows reach the same GPU through GPU paravirtualization; see the Docker Desktop/WSL2 page.

## Sources

- nvidia-smi manual page, "Driver Model", "Processes", "ECC Errors", "-r", "-dm/-fdm", "-pm", driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVML header `nvml.h`, `nvmlDeviceGetMemoryInfo` notes on WDDM vs Linux/TCC accounting, vendored in NVIDIA/go-nvml: https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
