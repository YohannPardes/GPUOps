---
title: "PYTORCH_ALLOC_CONF / PYTORCH_CUDA_ALLOC_CONF: expandable_segments, max_split_size_mb and other allocator options"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
license: "BSD-3-Clause (PyTorch docs), adapted"
retrieved: 2026-12-19
---

# PYTORCH_ALLOC_CONF: configuring the CUDA caching allocator

The caching allocator is configured with the environment variable **`PYTORCH_ALLOC_CONF`**. The older name **`PYTORCH_CUDA_ALLOC_CONF`** is an alias kept for backward compatibility, so either works. Set it before the process first touches CUDA:

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
# several options are comma-separated:
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
```

## expandable_segments (most useful against fragmentation)

`expandable_segments:True` (default False, marked experimental) lets the allocator create a segment and grow it later, instead of making one `cudaMalloc` segment per large (>2 MB) allocation. Without it, a workload whose sizes change slightly between iterations (for example batch size N, then N+1 in batched inference, or variable sequence lengths) leaves unusable free "slivers" at the end of many segments, and can OOM although plenty of memory is free in total. With expandable segments, the N+1 allocations tile into one growing segment per stream. Practitioners report it helps a lot for code that reshapes tensors heavily; benchmark your job with and without it.

## max_split_size_mb

Prevents the native allocator from splitting blocks larger than this size (MB). It can reduce fragmentation and let borderline workloads finish without OOM; performance cost ranges from zero to substantial. Default: unlimited. PyTorch recommends it as a **last resort** for a workload that aborts with out of memory and shows a large amount of inactive split blocks in `memory_stats()` / `memory_summary()`. Ignored with `backend:cudaMallocAsync`.

## Other options

- `backend`: `native` (default, PyTorch's allocator) or `cudaMallocAsync` (CUDA's stream-ordered allocator, CUDA 11.4+). Applies to all devices in the process. Several options below only work with `native`.
- `garbage_collection_threshold` (0 to 1, default 1.0): when GPU memory use exceeds this fraction, the allocator starts reclaiming old unused blocks, avoiding expensive release-everything-and-retry events. Useful for latency-sensitive servers. `native` only.
- `roundup_power2_divisions`: rounds allocation sizes to power-of-2 divisions for better block reuse, e.g. `[256:1,512:2,1024:4,>:8]`. `native` only.
- `max_non_split_rounding_mb`: lets larger cached non-split blocks serve smaller requests (default 20 MB of rounding), increasing reuse and avoiding `cudaMalloc` stalls.
- `large_segment_size_mb`: size of the allocator's large blocks (default 20 MB).
- `per_process_memory_fraction` (0 to 1): caps the memory the process can allocate on each device; exceeding it raises an out-of-memory error. With `throw_on_cudamalloc_oom:True`, requests that would exceed the cap fail immediately with a catchable `torch.OutOfMemoryError` instead of going to the driver, which lets an inference server reject one request and keep serving. Example: `PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95,throw_on_cudamalloc_oom:True`. The same cap is available in code as `torch.cuda.set_per_process_memory_fraction(0.5, device=0)`.
- Pinned host memory options: `pinned_use_cuda_host_register`, `pinned_num_register_threads`, `pinned_use_background_threads`, `pinned_reserve_segment_size_mb`, `pinned_max_round_threshold_mb` (PyTorch rounds pinned CPU allocations up to a power of 2 by default; `pinned_max_round_threshold_mb:0` turns the rounding off, PyTorch 2.14+), `pinned_max_cached_size_mb`.
- `graph_capture_record_stream_reuse` (experimental): reclaim memory during CUDA graph capture.

Related: `PYTORCH_NO_CUDA_MEMORY_CACHING=1` disables the cache entirely (debugging only).

## Choosing settings for the GPUOps fleet

- Sharing one GPU between jobs (for example on the 32 GB RTX 5090 workstation): give each process a cap with `per_process_memory_fraction` so one job cannot take all VRAM.
- Long-running jobs that OOM after hours with "reserved but unallocated" memory in the error: try `expandable_segments:True` first, then `max_split_size_mb`.
- Inference servers with varying batch sizes: `expandable_segments:True`, and optionally `garbage_collection_threshold`.

## Sources

- PyTorch "CUDA semantics", "Optimizing memory usage with PYTORCH_ALLOC_CONF": https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- PyTorch CUDA environment variables: https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
- ML Engineering book (CC BY-SA 4.0), experience with expandable_segments and pinned rounding: https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
