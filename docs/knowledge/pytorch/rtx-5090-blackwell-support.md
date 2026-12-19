---
title: "Running PyTorch on the RTX 5090 (Blackwell, sm_120): which builds work and how to check"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/RELEASE.md
license: "BSD-3-Clause (PyTorch source and docs), adapted"
retrieved: 2026-12-19
---

# Running PyTorch on the RTX 5090 (Blackwell, sm_120)

The GeForce RTX 5090 has compute capability 12.0 (`sm_120`, consumer Blackwell). A PyTorch build runs on it only if it contains `sm_120` kernels (or compatible PTX). This is the most common reason a new RTX 5090 "does not work with PyTorch".

## The symptom

When a GPU's compute capability is not in the build, PyTorch warns at CUDA initialization with a message of this form (from `torch/cuda/__init__.py`):

```
NVIDIA GeForce RTX 5090 with CUDA capability sm_120 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_50 sm_60 ... sm_90.
If you want to use the NVIDIA GeForce RTX 5090 GPU with PyTorch, please check the instructions at https://pytorch.org/get-started/locally/
```

Kernels then fail with errors such as "no kernel image is available for execution on the device".

## Which PyTorch builds include sm_120

From PyTorch's wheel build scripts (`TORCH_CUDA_ARCH_LIST` per CUDA version):

| PyTorch | CUDA build | Architectures compiled |
| :-- | :-- | :-- |
| 2.7.0 | cu128 | 7.5, 8.0, 8.6, 9.0, 10.0, 12.0+PTX (sm_50 to sm_70 removed as deprecated in CUDA 12.8) |
| 2.7.0 | cu126, cu118 | no 12.0: does **not** support the RTX 5090 |
| 2.8.0 | cu128 | 7.0, 7.5, 8.0, 8.6, 9.0, 10.0, 12.0 |
| 2.8.0 | cu129 | 7.0, 7.5, 8.0, 8.6, 9.0, 10.0, 12.0+PTX |
| 2.8.0 | cu126 | 5.0 to 9.0: does **not** support the RTX 5090 |
| 2.16 | cu132, cu134, cu135 | Turing 7.5, Ampere 8.0/8.6, Hopper 9.0, Blackwell 10.0 and 12.0 |

So: use a **CUDA 12.8 or newer** PyTorch build (PyTorch 2.7 or later with a `cu128`+ wheel). In PyTorch 2.7, CUDA 12.8 was the "experimental" CUDA; from 2.8 it is a stable build. Current releases (2.15, 2.16) build only for CUDA 13.x, all of which include Blackwell 12.0. Note that the A100 (8.0), H100 (9.0) and RTX 4090 (8.9 runs on the 8.6/8.0 code within the same major version) are covered by all these builds.

Install the right wheel by choosing the CUDA variant on the PyTorch "Get Started" page, which gives a command of the form `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

## How to check a machine

```python
import torch

print(torch.__version__, torch.version.cuda)  # e.g. 2.8.0+cu128 12.8
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # (12, 0) on an RTX 5090
print(torch.cuda.get_arch_list())  # must contain 'sm_120' (or compute_120 PTX)
```

Also make sure the NVIDIA driver supports the build's CUDA version (nvidia-smi's "CUDA Version" must be at least the wheel's CUDA version; see the drivers page).

## Compiling your own CUDA extensions for the RTX 5090

Custom CUDA extensions built with `torch.utils.cpp_extension` honour `TORCH_CUDA_ARCH_LIST`. Use `TORCH_CUDA_ARCH_LIST="12.0"` (or the name `Blackwell`, which expands to `10.0;10.3;12.0;12.1+PTX`). If unset, PyTorch builds for the visible GPUs, clamped to the highest capability the installed PyTorch supports. Third-party libraries with their own kernels (for example flash-attention or bitsandbytes builds) also need `sm_120` support in the version you install.

## Sources

- PyTorch RELEASE.md, compatibility and CUDA architecture matrix: https://github.com/pytorch/pytorch/blob/main/RELEASE.md
- PyTorch wheel build script v2.7.0: https://github.com/pytorch/pytorch/blob/v2.7.0/.ci/manywheel/build_cuda.sh
- PyTorch wheel build script v2.8.0: https://github.com/pytorch/pytorch/blob/v2.8.0/.ci/manywheel/build_cuda.sh
- `torch/cuda/__init__.py` (incompatible device warning): https://github.com/pytorch/pytorch/blob/main/torch/cuda/__init__.py
- `torch/utils/cpp_extension.py` (TORCH_CUDA_ARCH_LIST, named arches): https://github.com/pytorch/pytorch/blob/main/torch/utils/cpp_extension.py
