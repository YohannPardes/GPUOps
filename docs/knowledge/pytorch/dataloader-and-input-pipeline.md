---
title: "Keeping the GPU fed: DataLoader num_workers, pin_memory, non_blocking copies and avoiding CPU-GPU syncs"
kind: documentation
source: pytorch
url: https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
license: "BSD-3-Clause (PyTorch tutorials and docs), adapted; benchmarks adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Keeping the GPU fed: DataLoader and input pipeline

Low GPU utilization with a busy CPU usually means the GPU waits for data. This page complements the GPUOps CPU bottleneck runbook with PyTorch's recommendations.

## num_workers

`torch.utils.data.DataLoader` defaults to `num_workers=0`: data is loaded and augmented synchronously in the main process, and training waits for every batch. `num_workers > 0` loads batches in worker subprocesses, overlapping data loading with training. Tune the number to the workload, CPU, GPU and where the data lives.

A benchmark with a slow transform (ML Engineering book): average time per batch was 5.39 s with 0 workers, 3.90 with 1, 1.33 with 2, 0.84 with 3 and 0.88 with 4: big gains up to 3 workers, then flat. The book's rule of thumb: unless the DataLoader is very slow, 2 workers are typically enough; light loaders gain less. Each worker is a process with its own memory; on a node with 8 GPUs and 2 workers each that is 16 extra processes.

Notes:
- Workers started with `fork` that use other libraries' random generators can return identical random numbers; seed them with `worker_init_fn`.
- If GPU memory is not freed after training ends, leftover worker processes may still be alive.
- `persistent_workers=True` keeps workers alive between epochs (avoids restart cost each epoch).

## pin_memory and non_blocking

```python
loader = DataLoader(ds, batch_size=64, num_workers=4, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)
    y = y.to("cuda", non_blocking=True)
```

Host-to-GPU copies are much faster from pinned (page-locked) memory, and pinned memory enables asynchronous copies that overlap with compute (`non_blocking=True`). Measured on an A100 80GB PCIe: `pin_memory=True` + `non_blocking=True` 0.459 s vs 0.646 s for neither. Do not over-pin: pinned memory cannot be swapped and reduces RAM available to everything else.

## Avoid unnecessary CPU-GPU synchronization

Let the CPU run ahead of the GPU so its work queue stays full. These force a sync and stall the pipeline when done every step:

- `print(cuda_tensor)`, `cuda_tensor.item()`, `float(loss)` every iteration (log every N steps instead)
- copies such as `tensor.cuda()` / `cuda_tensor.cpu()` / `.to(device)` without `non_blocking`
- `cuda_tensor.nonzero()`
- Python control flow on GPU values, e.g. `if (cuda_tensor != 0).all():`

Create tensors directly on the GPU (`torch.rand(size, device="cuda")`) instead of creating on CPU and copying.

## Other cheap wins from PyTorch's tuning guide

- `torch.no_grad()` (or `torch.inference_mode()`) for validation and inference.
- `optimizer.zero_grad(set_to_none=True)` instead of zeroing gradients.
- `torch.backends.cudnn.benchmark = True` for convolutional networks with fixed input sizes (the autotuner picks the fastest convolution algorithm; may be non-deterministic and costs time when input sizes vary a lot).
- `channels_last` memory format for vision models with AMP.
- Disable debugging APIs in normal runs (anomaly detection, profilers).
- On multi-socket servers, bind processes to the NUMA node closest to their GPU (`nvidia-smi topo -m` shows CPU and NUMA affinity).

## Diagnosing a data-loading bottleneck

Time the wait for the next batch separately from forward/backward. If the wait is a large part of the step, add workers, move heavy transforms to preprocessing or the GPU, use faster storage, or cache the dataset. If GPU utilization stays low with ample workers, look for synchronizing calls in the loop.

## Sources

- PyTorch performance tuning guide (BSD-3-Clause): https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
- PyTorch "CUDA semantics", "Use pinned memory buffers": https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- PyTorch FAQ (DataLoader worker random seeds): https://github.com/pytorch/pytorch/blob/main/docs/source/notes/faq.md
- ML Engineering book, "DataLoader" and "Pinned memory and non-blocking device copy" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
