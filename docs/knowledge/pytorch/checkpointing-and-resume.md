---
title: "Saving and resuming training: checkpoint model, optimizer, scheduler, step and RNG; atomic writes; preemption"
kind: documentation
source: pytorch
url: https://github.com/pytorch/tutorials/blob/main/beginner_source/saving_loading_models.py
license: "BSD-3-Clause (PyTorch tutorials and docs), adapted; atomic-write note uses the Python docs (PSF license); checkpoint frequency guidance adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Saving and resuming training (checkpoints)

A job that can resume from a checkpoint survives crashes, OOM retries, node failures and cloud preemption with little lost work. This matters for GPUOps when a job is moved to another GPU or a spot node is reclaimed.

## What to save

Saving only `model.state_dict()` is enough for inference, not for resuming training. A general checkpoint is a dictionary:

```python
ckpt = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),  # Adam moments etc.; required to resume correctly
    "scheduler": scheduler.state_dict(),  # learning-rate schedule position
    "scaler": scaler.state_dict(),  # if using fp16 GradScaler
    "epoch": epoch,
    "step": global_step,  # also save the position inside the epoch / sampler
    "rng": {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    },
}
```

The optimizer's state dict holds buffers updated during training, so such a checkpoint is often 2-3x larger than the model alone. With DDP, save `model.module.state_dict()` (the unwrapped model) from rank 0 only.

## Loading to resume

```python
model = TheModelClass(...)
optimizer = TheOptimizerClass(model.parameters(), ...)
ckpt = torch.load(path, map_location="cuda:0", weights_only=True)
model.load_state_dict(ckpt["model"])
optimizer.load_state_dict(ckpt["optimizer"])
scheduler.load_state_dict(ckpt["scheduler"])
start_step = ckpt["step"] + 1
model.train()  # model.eval() instead if you only run inference
```

- `map_location` loads tensors onto the device you choose; use `"cpu"` to load a GPU checkpoint on a machine without that GPU, or `"cuda:0"` to pick the GPU.
- `weights_only=True` (the default since PyTorch 2.6 when no `pickle_module` is passed) only unpickles state dicts of tensors and some primitive types; it narrows, but does not remove, the risk from untrusted files. It rejects pre-1.6 (non-zipfile) checkpoints. Loading arbitrary pickled objects (`weights_only=False`) can execute code: only do it for files you trust. RNG state tensors and plain Python numbers load fine with `weights_only=True`.
- Call `model.train()` before resuming (dropout and batch norm in training mode) or `model.eval()` for inference.
- `tensor.to(device)` returns a copy; reassign it (`x = x.to(device)`).

## Write checkpoints atomically

A crash or preemption in the middle of `torch.save` leaves a truncated file. Write to a temporary file in the same directory, flush it to disk, then rename it over the final name:

```python
import os, torch


def save_atomic(obj, path):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())  # make sure the bytes are on disk
    os.replace(tmp, path)  # atomic rename on POSIX (same filesystem)
```

Python documents that `os.replace` silently replaces an existing file and that a successful rename is atomic (a POSIX requirement); it may fail across different filesystems, so keep the temporary file in the same directory. Keep the last **two** checkpoints rather than one, in case the newest is corrupt or incomplete.

## How often to checkpoint

Measure how long a save takes and pick a frequency where saving is a small share of training time. Example from BLOOM-176B training: a 2.3 TB checkpoint took 40 s on fast storage and was saved about every 3 hours, which cost about 0.37% of total training time; 5x slower IO, common on cloud storage without premium IO, would make it about 2%. Interruptible (spot) instances justify more frequent checkpoints, because notice before reclaim can be as short as two minutes.

## Resuming after preemption or failure

- Structure the script as: load the latest checkpoint if one exists -> initialize -> train from the saved step. Then the same command starts or resumes the job.
- `torchrun` restarts all processes on failure (with `--max-restarts`); each process loads the last snapshot and continues, so only progress since the last snapshot is lost. It also sets `RANK`, `WORLD_SIZE` and `LOCAL_RANK`.
- Graceful stop: catch `SIGTERM` (or a scheduler's early warning signal such as SLURM's `--signal=USR1@600`), finish the current step, save a checkpoint and exit. Plan for at least the time of one iteration plus one save, doubled for safety.
- For FSDP / sharded models, use PyTorch Distributed Checkpoint (DCP), which saves and loads sharded state dicts without gathering the full model on one GPU.

## Sources

- PyTorch tutorial "Saving and Loading Models" (general checkpoint, map_location, weights_only): https://github.com/pytorch/tutorials/blob/main/beginner_source/saving_loading_models.py
- PyTorch "Serialization semantics": https://github.com/pytorch/pytorch/blob/main/docs/source/notes/serialization.md
- PyTorch tutorial "Fault-tolerant Distributed Training with torchrun": https://github.com/pytorch/tutorials/blob/main/beginner_source/ddp_series_fault_tolerance.rst
- Python `os.replace` and `os.fsync` documentation (CPython Doc/library/os.rst): https://github.com/python/cpython/blob/main/Doc/library/os.rst
- ML Engineering book, "Fault Tolerance" (checkpoint frequency, preemption signals; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/fault-tolerance/README.md
- AWS EC2 docs, Spot interruption notice (two minutes; CC BY-SA 4.0): https://github.com/awsdocs/amazon-ec2-user-guide/blob/master/doc_source/spot-instance-termination-notices.md
