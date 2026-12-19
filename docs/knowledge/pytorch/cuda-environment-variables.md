---
title: "CUDA and PyTorch environment variables: CUDA_VISIBLE_DEVICES, CUDA_LAUNCH_BLOCKING, CUDA_DEVICE_ORDER, TF32 and allocator"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
license: "BSD-3-Clause (PyTorch docs), adapted"
retrieved: 2026-12-19
---

# CUDA and PyTorch environment variables

## Selecting GPUs: CUDA_VISIBLE_DEVICES

`CUDA_VISIBLE_DEVICES` is a comma-separated list of GPU IDs the CUDA runtime may use; `-1` (or an empty value) makes no GPU visible.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python job1.py   # job1 sees 4 GPUs as cuda:0..3
CUDA_VISIBLE_DEVICES=4,5     python job2.py   # job2 sees physical GPUs 4,5 as cuda:0,1
CUDA_VISIBLE_DEVICES=""      python job.py    # run on CPU, e.g. to get a clean traceback
```

Inside the process the visible GPUs are renumbered from 0. CUDA's default enumeration order may differ from nvidia-smi's; set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so that indices match nvidia-smi, or compare UUIDs (`torch.cuda.get_device_properties(i).uuid` vs `nvidia-smi -L`).

In containers, the NVIDIA Container Toolkit uses `NVIDIA_VISIBLE_DEVICES` (or `docker run --gpus`) to decide which GPUs the container gets; `CUDA_VISIBLE_DEVICES` then selects among those.

## Debugging

- `CUDA_LAUNCH_BLOCKING=1`: makes CUDA calls synchronous. CUDA errors ("device-side assert triggered", "illegal memory access") are otherwise reported at a later, unrelated line because kernels run asynchronously; with this set the traceback points at the failing op. Can be slow; in one large training run it caused no slowdown, so measure.
- `PYTORCH_NO_CUDA_MEMORY_CACHING=1`: disables the caching allocator (for memory checkers such as compute-sanitizer).
- `TORCH_SHOW_CPP_STACKTRACES=1`: adds C++ stack traces to errors.
- `PYTORCH_NVML_BASED_CUDA_CHECK=1`: check CUDA availability via NVML instead of initializing the CUDA runtime; can help when forked processes fail with a CUDA initialization error.
- `CUDA_MODULE_LOADING=EAGER`: load all CUDA kernels at start instead of lazily (uses more memory; for measurements only).

## Memory allocator

- `PYTORCH_ALLOC_CONF` (alias `PYTORCH_CUDA_ALLOC_CONF`): caching allocator options such as `expandable_segments:True`, `max_split_size_mb:<MB>`, `garbage_collection_threshold:<0-1>`, `per_process_memory_fraction:<0-1>`. See the allocator configuration page.

## Precision

- `NVIDIA_TF32_OVERRIDE=0`: disables TF32 globally for all kernels, overriding PyTorch settings.
- `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`: forces TF32 on, overriding `set_float32_matmul_precision`.

## cuBLAS / cuDNN workspaces

- `CUBLAS_WORKSPACE_CONFIG` (format `:SIZE:COUNT`, size in KiB, pairs can repeat) sets the cuBLAS workspace per allocation; `:4096:2:16:8` means 2 x 4096 KiB + 8 x 16 KiB, and `:0:0` disables workspaces.
- `CUBLASLT_WORKSPACE_SIZE`, `CUDNN_CONV_WSCAP_DBG`: similar for cuBLASLt and cuDNN.
- `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT`: cache limit for cuDNN v8 execution plans (default 10000, about 2 GiB).

## Distributed / NCCL (see the NCCL page)

- `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=...`, `NCCL_SOCKET_IFNAME=eth0`, `TORCH_NCCL_*` watchdog and flight recorder variables, `TORCH_DISTRIBUTED_DEBUG=INFO|DETAIL`.
- `torchrun` sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` for each process.

## Sources

- PyTorch "CUDA Environment Variables": https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
- PyTorch "CUDA semantics", memory management: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- ML Engineering book (CC BY-SA 4.0), "Dealing with Async CUDA bugs" and `CUDA_DEVICE_ORDER`: https://github.com/stas00/ml-engineering/blob/master/debug/pytorch.md
