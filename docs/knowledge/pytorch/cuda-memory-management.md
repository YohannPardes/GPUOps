---
title: "PyTorch CUDA memory: the caching allocator, memory_allocated vs memory_reserved vs nvidia-smi, empty_cache"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
license: "BSD-3-Clause (PyTorch docs), adapted"
retrieved: 2026-12-19
---

# PyTorch CUDA memory: the caching allocator

## Why nvidia-smi shows more memory than your tensors use

PyTorch uses a **caching memory allocator** for CUDA. When a tensor is freed, its memory goes back to PyTorch's cache, not to the driver, so the next allocation is fast and needs no device synchronization. The cached-but-unused memory still shows as used in `nvidia-smi` (and in NVML / GPUOps telemetry).

Three numbers to keep apart:

| What | How to read it | Includes |
| :-- | :-- | :-- |
| Memory occupied by live tensors | `torch.cuda.memory_allocated()`, peak: `torch.cuda.max_memory_allocated()` | only tensors |
| Memory managed by the caching allocator | `torch.cuda.memory_reserved()`, peak: `torch.cuda.max_memory_reserved()` | tensors + cached free blocks |
| What the GPU reports for the process | `nvidia-smi`, NVML, `torch.cuda.mem_get_info()` / `torch.cuda.device_memory_used()` | reserved memory + CUDA context and kernels + memory allocated outside PyTorch (e.g. NCCL, cuBLAS workspaces, other libraries) |

So `nvidia-smi >= memory_reserved >= memory_allocated`. The CUDA context and preloaded kernels alone typically take 0.5-2 GiB, and `torch.distributed`/NCCL another 1-2 GiB; neither appears in `memory_allocated`.

## torch.cuda.empty_cache()

`torch.cuda.empty_cache()` releases all **unused** cached blocks back to the driver so that *other* processes can use them (it lowers what nvidia-smi shows). It does not free memory held by live tensors, so it cannot give *your* PyTorch program more memory than before: the allocator would have reused those cached blocks anyway. Calling it in a training loop mostly costs speed. It is useful when a long-lived process (a notebook, an inference server) should hand memory back to other jobs on a shared GPU.

To actually free memory: drop references (`del tensor`, don't keep losses with graph history, `optimizer.zero_grad(set_to_none=True)`), then optionally `empty_cache()`.

## Detailed statistics

```python
import torch

print(torch.cuda.memory_summary())  # human-readable table of allocator state
stats = (
    torch.cuda.memory_stats()
)  # dict: allocated/reserved/active/inactive split bytes, num_alloc_retries, num_ooms ...
free, total = torch.cuda.mem_get_info()  # what the driver says is free on this device
torch.cuda.reset_peak_memory_stats()  # reset the max_* counters, e.g. per epoch
```

`memory_stats()` and `memory_summary()` are the tools for tuning allocator options such as `max_split_size_mb` (see the allocator configuration page). A large "inactive split" amount means fragmentation; a growing `num_alloc_retries` means the allocator had to flush its cache and retry `cudaMalloc`, which is slow.

## Memory fragmentation

Fragmentation happens when enough total memory is free but not in a block large enough for the next request. Typical triggers are changing tensor shapes (variable sequence lengths, a changing batch size in inference) and lots of reshaping. Symptoms: an OOM whose message says a lot of memory is "reserved by PyTorch but unallocated". Remedies: `PYTORCH_ALLOC_CONF=expandable_segments:True`, preallocating with the largest shape first (see below), or `max_split_size_mb`.

## Preallocate for variable-length inputs

For NLP or speech models with variable sequence length, PyTorch's performance tuning guide suggests: run one forward and backward pass with a batch of the **maximum** sequence length first (without an optimizer step), zero the gradients, then train normally. This fills the cache with buffers of the maximum size, which later iterations reuse, avoiding fragmentation and unexpected OOMs.

## Disabling the cache for debugging

`PYTORCH_NO_CUDA_MEMORY_CACHING=1` disables caching, which makes memory checkers such as `compute-sanitizer` (formerly `cuda-memcheck`) see every allocation. It is slow; use it only to debug.

## Memory not freed after a process exits

If GPU memory stays used after your Python program ended, some subprocess (e.g. DataLoader workers) is likely still alive. Find and kill it (`ps -elf | grep python`, `nvidia-smi` process list on Linux).

## Sources

- PyTorch "CUDA semantics", Memory management: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- PyTorch FAQ ("My GPU memory isn't freed properly"): https://github.com/pytorch/pytorch/blob/main/docs/source/notes/faq.md
- PyTorch "Understanding CUDA Memory Usage" (non-PyTorch allocations, `device_memory_used`): https://github.com/pytorch/pytorch/blob/main/docs/source/torch_cuda_memory.md
- PyTorch performance tuning guide (preallocation), BSD-3-Clause: https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
- ML Engineering book (CC BY-SA 4.0), CUDA context and torch.distributed overhead: https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
