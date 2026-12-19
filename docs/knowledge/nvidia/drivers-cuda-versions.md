---
title: "NVIDIA driver vs CUDA toolkit vs CUDA runtime: versions and compatibility"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
license: "NVIDIA copyright; summarized in our own words with links. PyTorch matrix from pytorch/pytorch RELEASE.md (BSD-3-Clause)"
retrieved: 2026-12-19
---

# NVIDIA driver vs CUDA toolkit vs CUDA runtime

Three different things are called "the CUDA version", which causes most version confusion.

## The three versions

1. **Driver version** (e.g. 550.90.12, 620.73.04): the NVIDIA kernel driver plus the user-mode CUDA driver library (`libcuda`). nvidia-smi shows it as "Driver Version" (newer releases: KMD Version).
2. **The driver's CUDA version** ("CUDA Version" in the nvidia-smi header, newer releases: "CUDA UMD Version"): the **highest** CUDA version this driver supports. It is a property of the driver, not of anything you installed. NVIDIA's nvidia-smi manual says it is usually, but not always, the version of the installed toolkit.
3. **CUDA toolkit / runtime version**: what an application was built with. `nvcc --version` shows an installed toolkit; `python -c "import torch; print(torch.version.cuda)"` shows the CUDA runtime bundled in the PyTorch wheel (for example `12.8` for a `+cu128` wheel). PyTorch pip wheels bring their own CUDA runtime libraries, so a system-wide CUDA toolkit is not needed to run PyTorch; only the driver is.

Rule: **the driver must be new enough for the CUDA runtime the application uses.** A newer driver runs applications built with older CUDA versions (backward compatibility). An older driver cannot run an application built for a newer CUDA major version.

## Minimum drivers (CUDA minor version compatibility)

Within a CUDA major version, applications can run on any driver at or above that major version's minimum ("minor version compatibility"), with some features possibly requiring the newer driver. NVIDIA's CUDA Toolkit release notes list (as returned by a web search of those notes; the notes themselves could not be fetched):

| CUDA major | Minimum Linux x86_64 driver | Minimum Windows x86_64 driver |
| :-- | :-- | :-- |
| CUDA 12.x | >= 525.60.13 | >= 528.33 (older notes say 527.41) |
| CUDA 11.x (11.1-11.8) | >= 450.80.02 | >= 452.39 |

The minimum for CUDA 13.x was not confirmed by our sources; check the "CUDA Toolkit and Corresponding Driver Versions" table in the release notes. Each toolkit release also names a bundled driver version that is newer than these minimums, and a new GPU model is only supported by driver releases that know it, so a recently released card such as the RTX 5090 needs a recent driver regardless of the CUDA version.

## PyTorch: which CUDA builds exist

From PyTorch's release compatibility matrix (stable CUDA builds; "experimental" ones in parentheses):

| PyTorch | CUDA builds |
| :-- | :-- |
| 2.7 | 11.8, 12.6 (12.8 experimental) |
| 2.8 | 12.6, 12.8 (12.9 experimental) |
| 2.9 | 12.6, 12.8 (13.0 experimental) |
| 2.10 | 12.6, 12.8 (13.0 experimental) |
| 2.11 | 12.6, 12.8, 13.0 |
| 2.12 / 2.13 | 12.6, 13.0 (13.2 experimental) |
| 2.14 | 12.6, 13.0, 13.2 |
| 2.15 | 13.2 (13.4 experimental) |
| 2.16 | 13.2 (13.4, 13.5 experimental) |

PyTorch's policy is to support the latest 2 minor CUDA versions. For the RTX 5090 (`sm_120`) see the Blackwell support page: only builds with CUDA 12.8 or newer contain `sm_120` code.

## Checking versions

```bash
nvidia-smi                       # driver version + highest supported CUDA
nvidia-smi --query-gpu=driver_version,compute_cap --format=csv
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

Typical symptom of a driver that is too old for the PyTorch build: `torch.cuda.is_available()` returns False (PyTorch's availability check never throws; it returns no devices when the driver is missing or cannot be initialized) and CUDA calls fail with a driver/runtime version error. Fix by updating the driver, or install a PyTorch build for an older CUDA version.

## CUDA_VISIBLE_DEVICES and device order

- `CUDA_VISIBLE_DEVICES=0,2` makes only GPUs 0 and 2 visible to a CUDA program (they become `cuda:0` and `cuda:1` inside it); `CUDA_VISIBLE_DEVICES=""` or `-1` hides all GPUs.
- The CUDA order can differ from nvidia-smi's order unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set.

## Sources

- nvidia-smi manual page (KMD/CUDA UMD Version), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVIDIA CUDA Toolkit release notes (driver table; summarized from web search results): https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- NVIDIA CUDA compatibility guide: https://docs.nvidia.com/deploy/cuda-compatibility/
- PyTorch RELEASE.md (compatibility matrix, BSD-3-Clause): https://github.com/pytorch/pytorch/blob/main/RELEASE.md
- PyTorch CUDA environment variables: https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
- JAX installation guide (driver at least as new as the toolkit's corresponding driver): https://github.com/jax-ml/jax/blob/main/docs/installation.md
- `CUDA_DEVICE_ORDER` note: ML Engineering book (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
