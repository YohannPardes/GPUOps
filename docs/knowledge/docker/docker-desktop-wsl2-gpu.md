---
title: "GPUs in Docker Desktop and WSL2 on Windows (GPU paravirtualization)"
kind: documentation
source: docker
url: https://github.com/docker/docs/blob/main/content/manuals/desktop/features/gpu.md
license: "Apache-2.0 (Docker docs) and CC BY 4.0 (Microsoft WSL docs), adapted"
retrieved: 2026-12-19
---

# GPUs in Docker Desktop and WSL2 on Windows

The GPUOps `workstation` runs Windows 11 with an RTX 5090. Linux containers and Linux tools on that machine reach the GPU through **WSL 2** with NVIDIA GPU paravirtualization (GPU-PV).

## Requirements (Docker Desktop)

- Windows 10 or Windows 11 with an NVIDIA GPU, kept up to date.
- An up-to-date NVIDIA Windows driver that supports WSL 2 GPU paravirtualization. The driver is installed on **Windows**; Linux distributions in WSL use it through GPU-PV.
- The latest WSL 2 Linux kernel: run `wsl --update`.
- Docker Desktop with the **WSL 2 backend** turned on. `--gpus` passthrough to Linux containers is only available on Windows with the WSL 2 backend.

## Check that it works

```powershell
docker run --rm -it --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark
```

The output names the GPU and its compute capability (e.g. "GPU Device 0: ... with compute capability X.Y") and prints a GFLOP/s figure. The CUDA samples are not meant for performance measurement.

Inside a WSL 2 distribution, `nvidia-smi` should list the GPU too.

## Docker engine directly inside WSL (without Docker Desktop)

Microsoft's guide: install the latest NVIDIA Windows driver, install Docker Engine inside the WSL distribution, then install the NVIDIA Container Toolkit in that distribution (see the Linux Container Toolkit page; Microsoft's page still shows the older `nvidia-docker2` package). Then run GPU containers as on Linux, for example an NVIDIA NGC framework container:

```bash
docker run --gpus all -it --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 nvcr.io/nvidia/pytorch:<tag>
```

## Things that differ from native Linux

- The Windows host's driver model is WDDM, so per-process GPU memory reporting is limited (see the Windows WDDM/TCC page), and the Windows desktop shares the GPU's memory with WSL and containers.
- GPU access goes through a virtualization layer; native Linux or Windows processes are the reference for performance measurements.
- NVIDIA's CUDA on WSL User Guide is the reference for supported features and limitations.

## Sources

- Docker docs, "GPU support in Docker Desktop for Windows" (Apache-2.0): https://github.com/docker/docs/blob/main/content/manuals/desktop/features/gpu.md
- Microsoft WSL docs, "Get started with GPU acceleration for ML in WSL" (CC BY 4.0): https://github.com/MicrosoftDocs/WSL/blob/main/WSL/tutorials/gpu-compute.md
- NVIDIA CUDA on WSL User Guide (official, not fetched): https://docs.nvidia.com/cuda/wsl-user-guide/index.html
