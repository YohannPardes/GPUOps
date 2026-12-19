---
title: "Debugging CUDA out of memory (OOM) in PyTorch: reading the error, common causes, memory snapshots"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/torch_cuda_memory.md
license: "BSD-3-Clause (PyTorch docs), adapted; OOM walkthrough adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Debugging CUDA out of memory (OOM) in PyTorch

This page complements the GPUOps runbook RB-201 (CUDA out of memory) with PyTorch's own tools.

## Reading the OOM message

A recent PyTorch OOM looks like:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 55.88 GiB. GPU 0 has a total capacity of 178.35 GiB of which 10.00 GiB is free. Including non-PyTorch memory, this process has 168.34 GiB memory in use. Of the allocated memory 167.64 GiB is allocated by PyTorch, and 4.62 MiB is reserved by PyTorch but unallocated. ...
```

- **Tried to allocate X**: the single request that failed.
- **total capacity / free**: the device as the driver sees it.
- **this process has ... in use**: everything this process holds, including the CUDA context and non-PyTorch allocations. If it is much smaller than total minus free, **another process** is using the GPU.
- **allocated by PyTorch**: live tensors.
- **reserved by PyTorch but unallocated**: cached free blocks. If this is large (GBs) while the request failed, the memory is **fragmented**: try `PYTORCH_ALLOC_CONF=expandable_segments:True`.
- The Python traceback points at the line in `forward` that allocated; OOMs in `backward` are harder to attribute because backward code is auto-generated.

## Common causes and fixes

From the PyTorch FAQ and practice:

1. **Batch size, sequence length or model too large**: an OOM right after start. Reduce batch size (if 8 OOMs but 7 fits, use 7, not 4), use gradient accumulation to keep the effective batch, mixed precision (bf16), gradient checkpointing, or a GPU with more memory if the model itself does not fit.
2. **Accumulating autograd history across iterations**: `total_loss += loss` keeps every iteration's graph alive; write `total_loss += loss.item()` or `float(loss)`, or `.detach()`.
3. **Holding references you don't need**: locals survive until their scope ends (`del intermediate` when done); tensors stored on objects live as long as the object.
4. **Very long sequences in RNNs**: memory grows linearly with sequence length in backpropagation through time; truncate.
5. **Huge linear layers**: `nn.Linear(m, n)` uses O(nm) memory, and you need at least twice the weights for gradients.
6. **Recovering from OOM inside `except`**: the exception holds a reference to the stack frame, so its tensors cannot be freed; set a flag in `except` and do the recovery outside it.
7. **Inference without `torch.no_grad()` / `torch.inference_mode()`**: activations are kept for a backward that never comes.
8. **Fragmentation over long runs**: an OOM after hours with lots of "reserved but unallocated": see the allocator configuration page.
9. **Another process on the same GPU** (notebook, inference server, zombie DataLoader workers): check `nvidia-smi`. On Windows/WDDM per-process memory isn't shown, so compare total used with your process's `torch.cuda.memory_reserved()`.

## Memory snapshots: seeing what used the memory

PyTorch can record every allocation with its Python stack trace and dump a snapshot:

```python
import torch

torch.cuda.memory._record_memory_history(max_entries=100000)  # start recording (tracebacks + events)
try:
    train_some_steps()
finally:
    torch.cuda.memory._dump_snapshot("my_snapshot.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)  # stop recording
```

Drag and drop the pickle onto https://pytorch.org/memory_viz. The viewer runs locally in the browser and uploads nothing.

- **Active Memory Timeline**: every live tensor over time; hover to see the stack trace that allocated it. A staircase that never comes down is a leak.
- **Allocator State History**: each `cudaMalloc` segment and how it is split into blocks and free space; OOMs appear as OOM events. Looking at the state at the OOM shows why an allocation failed although reserved memory existed (fragmentation).
- Snapshots only see memory allocated through PyTorch's allocator. NCCL, cuBLAS workspaces and libraries calling `cudaMalloc` directly are invisible; compare with `torch.cuda.device_memory_used()` (or pynvml) to spot non-PyTorch allocations.
- `record_pinned_host_memory=True` also records pinned CPU memory (not yet shown by the web viewer).

You can also dump a snapshot automatically on OOM by catching `torch.OutOfMemoryError` and calling `_dump_snapshot` there (outside heavy recovery logic).

## Quick numbers inside the job

```python
print(torch.cuda.memory_summary(abbreviated=True))
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak tensors")
print(torch.cuda.max_memory_reserved() / 2**30, "GiB peak reserved")
```

Log the peak per step or epoch: steady growth over hours points to a leak (see the memory leak runbook), a flat peak near the card's capacity to a batch that is simply too big.

## Sources

- PyTorch "Understanding CUDA Memory Usage" (snapshots, visualizer): https://github.com/pytorch/pytorch/blob/main/docs/source/torch_cuda_memory.md
- PyTorch FAQ (out of memory causes): https://github.com/pytorch/pytorch/blob/main/docs/source/notes/faq.md
- PyTorch "CUDA semantics", Memory management: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- ML Engineering book (CC BY-SA 4.0), "Debugging CUDA OOM" and batch size advice: https://github.com/stas00/ml-engineering/blob/master/debug/pytorch.md
