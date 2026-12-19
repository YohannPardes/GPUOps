---
title: "GPU health checks and diagnostics: dcgmi diag, GPU reset, recovery action, bad nodes and stragglers"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
license: "CC BY-SA 4.0 (Stas Bekman, Machine Learning Engineering Open Book), adapted, plus NVIDIA nvidia-smi manual summarized in our own words; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# GPU health checks and diagnostics

## Quick health checks on a node

```bash
nvidia-smi -L                                   # are all GPUs visible? (with UUIDs)
nvidia-smi -q | grep -i correctable | grep -v 0 # any ECC errors? (empty = good)
nvidia-smi --query-remapped-rows=gpu_bus_id,remapped_rows.pending,remapped_rows.failure --format=csv
nvidia-smi -q -d PERFORMANCE                    # any clocks event reason Active?
sudo dmesg -T | grep -i xid                     # driver-reported errors
nvidia-smi nvlink -e                            # NVLink error counters (data center GPUs)
```

A missing GPU (fewer UUIDs than expected) on a freshly rented VM is a broken node: give it back. A GPU that shows in `lspci` but not in nvidia-smi, or nvidia-smi exiting with return code 15, means "the GPU has fallen off the bus" (Xid 79).

## DCGM diagnostics: dcgmi diag

NVIDIA DCGM (Data Center GPU Manager) includes `dcgmi diag`, which stress-tests GPUs and reports pass/fail per test and GPU. It targets data center GPUs.

- `dcgmi diag -r 2`: a few minutes; in practice often enough to find a faulty GPU.
- `dcgmi diag -r 3`: about 10 minutes on an 8-GPU node.
- `dcgmi diag -r 4`: more than an hour; the only level that may catch silent data corruption, and even then not always.

Example of a failure it reports: "GPU 3 has uncorrectable memory errors and row remappings are pending", or "GPU 0 Thermal violations totaling 13.3 seconds ... Verify that the cooling on this machine is functional". Save the output (`dcgmi diag -r 2 | tee dcgmi-r2-$(hostname).txt`); an RMA request also asks for the output of `nvidia-bug-report.sh`.

## Resetting a GPU and the GPU Recovery Action field

`nvidia-smi -q` reports **GPU Recovery Action**, the driver's instruction for clearing a fault:

- **None**: nothing needed.
- **Reset**: e.g. after an uncontained memory error. Stop all GPU processes, `nvidia-smi -r`, then start new processes.
- **Reboot**: e.g. after a UVM fatal error; the OS may be inconsistent. A warm reboot is enough.
- **Drain P2P**: stop processes doing peer-to-peer traffic, then query again.
- **Drain and Reset**: e.g. a contained HBM uncorrectable error. The GPU runs at reduced capacity (some memory offlined). Schedule no new work, let current jobs finish or checkpoint, then reset to regain full capacity.
- **Bus Reset**: `nvidia-smi -r bus`. **System Reboot**: reboot the whole platform.

`nvidia-smi -r -i <id>` resets one GPU; it fails if any process (including monitoring agents) holds the GPU. NVIDIA does not guarantee a reset works in every case; verify health afterwards and power-cycle if needed. On Windows the reset is a driver restart of the GPU.

## Tracking bad GPUs by UUID (cloud)

Cloud providers may hand you the same broken node again after you release it. Before discarding a bad node, log its GPU UUIDs:

```bash
nvidia-smi -q | grep UUID > nvidia-uuids.$(hostname).$(date '+%Y-%m-%d-%H:%M').txt
```

and compare new nodes against your list. Report bad nodes to the provider so they are taken out of rotation.

Index vs UUID: nvidia-smi's index and `CUDA_VISIBLE_DEVICES` both count from 0, but the orders only match if `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set or the driver happens to enumerate that way. Compare `torch.cuda.get_device_properties(i).uuid` with nvidia-smi's UUID before reporting a GPU by index.

## Stragglers: slow but "healthy" GPUs

A straggler GPU throws no Xids and passes health checks, yet runs slower than its peers, and a multi-GPU job runs at the pace of its slowest GPU. Causes include silicon variation, poor cooling of one slot (it hits its thermal budget first) and a reduced PCIe link. Find it by running the same workload on every GPU at once and comparing step times; then record `nvidia-smi -i <id> --format=csv --query-gpu=index,uuid,serial,pci.bus_id,vbios_version` and report it with per-GPU numbers.

## "GPU-Util 100%" does not prove a healthy, busy GPU

GPU-Util has been seen at 100% on all GPUs when one GPU stopped responding and the others were blocked waiting on it in a collective. Combine utilization with power draw, SM clock and job progress (step time) before concluding the GPU is working.

## Sources

- ML Engineering book, "Troubleshooting NVIDIA GPUs" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
- nvidia-smi manual page (GPU Recovery Action, -r, return codes), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVIDIA DCGM: https://github.com/NVIDIA/DCGM
