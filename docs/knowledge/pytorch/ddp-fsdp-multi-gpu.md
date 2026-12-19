---
title: "Multi-GPU training in PyTorch: DataParallel vs DDP vs FSDP2, torchrun, and when to use which"
kind: documentation
source: pytorch
url: https://github.com/pytorch/tutorials/blob/main/beginner_source/dist_overview.rst
license: "BSD-3-Clause (PyTorch docs and tutorials), adapted; one measurement from the ML Engineering book (CC BY-SA 4.0)"
retrieved: 2026-12-19
---

# Multi-GPU training in PyTorch: DDP vs FSDP

## Which parallelism to use

PyTorch's distributed overview gives this guidance:

1. **DistributedDataParallel (DDP)** if the model fits on one GPU and you want to scale training across GPUs. Each GPU holds a full replica, processes its own slice of data, and gradients are averaged with all-reduce before each optimizer step.
2. **FullyShardedDataParallel (FSDP2, `fully_shard`)** when the model does **not** fit on one GPU. FSDP1 is deprecated.
3. **Tensor Parallel (TP)** and/or **Pipeline Parallel (PP)** when FSDP2 reaches its scaling limits.

Use DDP instead of `torch.nn.DataParallel` even on a single machine: DDP runs one process per GPU, avoiding Python GIL overhead, while DataParallel uses threads in one process and is slower. Use the **NCCL** backend for GPUs (Gloo for CPU; Gloo is the fallback if NCCL has problems on Ethernet, but slower).

## DDP in practice

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
model = DDP(MyModel().cuda(local_rank), device_ids=[local_rank])
# use a DistributedSampler so each rank sees a different shard of the data
```

Launch with `torchrun --nproc_per_node=2 train.py` (one process per GPU). torchrun sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK` and restarts processes on failure for fault-tolerant training.

Tips from PyTorch's tuning guide:
- With gradient accumulation, wrap the first N-1 micro-batches in `model.no_sync()` to skip unnecessary all-reduces.
- With `find_unused_parameters=True`, keep the order of layers in the constructor the same as the execution order.
- Memory: each GPU holds the full model, gradients and optimizer states, plus NCCL buffers (about 1-2 GiB per GPU in measurements).

## FSDP2 in practice

FSDP shards parameters, gradients and optimizer states across GPUs:
- Outside forward/backward, parameters are sharded.
- Before a layer's forward/backward, its parameters are all-gathered; inside backward, gradients are reduce-scattered into shards.
- The optimizer updates sharded parameters, so optimizer states are sharded too.

FSDP can be seen as splitting DDP's all-reduce into reduce-scatter and all-gather.

```python
from torch.distributed.fsdp import fully_shard

model = Transformer()
for layer in model.layers:
    fully_shard(layer)  # shard each block first
fully_shard(model)  # then the root
optim = torch.optim.Adam(model.parameters(), lr=1e-2)  # build the optimizer after sharding
```

Parameters become DTensors sharded on dim 0. Save and load checkpoints with PyTorch Distributed Checkpoint (DCP) to avoid gathering the full model. FSDP2 prefetches the next layer's all-gather to overlap communication with compute.

## Interconnect matters

DDP and FSDP communicate every step. On NVLink-connected A100/H100 (600-900 GB/s duplex per GPU) this is cheap; on GeForce cards (RTX 4090/5090) all traffic goes over PCIe (about 31 GB/s per direction for PCIe 4.0 x16, 63 GB/s for PCIe 5.0 x16), so FSDP across consumer cards can be communication-bound. Check `nvidia-smi topo -m`.

## AMP with DDP/FSDP

Data-parallel training works with automatic mixed precision. With DDP at one GPU per process, autocast and GradScaler work unchanged.

## Sources

- PyTorch tutorial "PyTorch Distributed Overview": https://github.com/pytorch/tutorials/blob/main/beginner_source/dist_overview.rst
- PyTorch tutorial "Getting Started with FSDP2": https://github.com/pytorch/tutorials/blob/main/intermediate_source/FSDP_tutorial.rst
- PyTorch "CUDA semantics", "Use nn.parallel.DistributedDataParallel instead of multiprocessing or nn.DataParallel": https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- PyTorch `torch.distributed` docs ("Which backend to use?"): https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md
- PyTorch performance tuning guide: https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
- PyTorch tutorial "Fault-tolerant Distributed Training with torchrun": https://github.com/pytorch/tutorials/blob/main/beginner_source/ddp_series_fault_tolerance.rst
- NCCL memory overhead measurement, ML Engineering book (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
