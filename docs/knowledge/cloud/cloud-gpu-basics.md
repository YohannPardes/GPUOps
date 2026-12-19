---
title: "Renting cloud GPUs: on-demand vs spot/interruptible, preemption, and what to check on a rented A100/H100"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/training/fault-tolerance/README.md
license: "CC BY-SA 4.0 (ML Engineering book; AWS EC2 user guide), adapted; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Renting cloud GPUs: on-demand vs spot, preemption, and first checks

GPUOps can burst jobs to cloud nodes (in `fleet.yaml`: up to 2 cloud nodes, at most USD 3.00/hour in total, idle nodes stopped after 15 minutes, and allowed models RTX 4090, A100 80GB and H100 80GB). Any cloud spend needs a person's approval (policy POL-01). This page is vendor-neutral background.

## On-demand vs spot / interruptible

- **On-demand**: you pay the listed hourly price and keep the machine until you stop it.
- **Spot / preemptible / interruptible**: spare capacity at a lower price that the provider can take back. On AWS EC2, a Spot Instance interruption notice is issued **two minutes** before the instance is stopped or terminated (no two-minute warning when the interruption behaviour is hibernation). Other providers give different, sometimes shorter, notice; check your provider.
- **Reserved / committed**: long-term commitments; advertised prices are often negotiable for bulk or 1-3 year terms, and smaller ("tier 2") clouds are often cheaper than the largest ones.

Spot is good for jobs that checkpoint often and can resume anywhere; it is a poor fit for long jobs without checkpoints.

## Surviving preemption

- Checkpoint frequently and atomically (see the checkpointing page), and keep the last two checkpoints locally or on durable storage.
- Catch the termination signal (`SIGTERM`) or the provider's interruption notice, finish or abandon the current step, save, and exit within the notice window. A save that takes longer than the notice is useless: measure your save time.
- Make the training script resumable: on start, load the latest checkpoint if present and continue from its step.
- On HPC schedulers such as SLURM, ask for an early warning signal (e.g. `--signal=USR1@600`, 10 minutes before the time limit) and save when it arrives; the default `SIGTERM` comes only about 30-60 s before the kill.

## What to expect from a rented A100 / H100

- Know the variant: SXM (NVLink/NVSwitch, higher power and bandwidth) vs PCIe; for H100 the PCIe card has noticeably lower compute (756 vs 989 dense BF16 TFLOPS) and memory bandwidth (2.0 vs 3.35 TB/s). Check `nvidia-smi --query-gpu=name,power.limit --format=csv`.
- Usable memory is a little below the nominal 80 GB (ECC, driver reservation, CUDA context).
- Throughput depends on the rest of the machine too: CPU count for data loading, local disk or network storage speed, and inter-node networking for multi-node jobs. An expensive GPU idles if data cannot reach it.
- New nodes can be bad: early in a new GPU generation failure rates can be high, and with dynamic allocation you may receive nodes other users rejected.

## First checks on a freshly rented node

```bash
nvidia-smi -L                                   # expected number of GPUs, note the UUIDs
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
nvidia-smi -q | grep -i correctable | grep -v 0 # ECC errors (should print nothing)
nvidia-smi --query-remapped-rows=gpu_bus_id,remapped_rows.pending,remapped_rows.failure --format=csv
nvidia-smi topo -m                              # NVLink between GPUs?
python -c "import torch; print(torch.cuda.device_count(), torch.version.cuda)"
```

Keep a log of GPU UUIDs of bad nodes, so you notice when the provider gives you the same broken machine again, and report bad nodes. If `dcgmi` is installed, `dcgmi diag -r 2` takes a few minutes and catches most faulty GPUs.

## Cost hygiene

- Stop idle nodes (GPUOps does this after `idle_stop_minutes`).
- Renting a bigger GPU only helps if the model cannot fit; an OOM from too large a batch is fixed by a smaller batch or gradient accumulation.
- Data transfer and storage are billed separately by many providers.

## Sources

- ML Engineering book, "Fault Tolerance" (checkpoint frequency, preemption, fixed vs dynamic allocations; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/fault-tolerance/README.md
- ML Engineering book, Accelerators chapter ("How to get the best price", H100 SXM vs PCIe; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
- ML Engineering book, NVIDIA troubleshooting (node checks, UUID tracking; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
- AWS EC2 user guide, Spot Instance interruption notices (CC BY-SA 4.0, archived docs repo): https://github.com/awsdocs/amazon-ec2-user-guide/blob/master/doc_source/spot-instance-termination-notices.md
