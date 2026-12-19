---
title: "GPU memory errors: ECC (SBE/DBE), volatile vs aggregate counters, page retirement and row remapping"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
license: "CC BY-SA 4.0 (Stas Bekman, Machine Learning Engineering Open Book), adapted, plus NVIDIA nvidia-smi manual summarized in our own words; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# GPU memory errors: ECC, page retirement and row remapping

Data center GPUs such as the A100 and H100 protect their HBM memory with ECC (error-correcting code). GeForce cards (RTX 4090, RTX 5090) report little or none of this; on them many of the fields below read `N/A`.

## Correctable vs uncorrectable errors

- **SBE** (single-bit ECC error), reported as *correctable*: the hardware fixed the value; the application is not affected.
- **DBE** (double-bit ECC error), reported as *uncorrectable*: the data is wrong and the error is detected but not fixed. The application that touched the memory is killed (Xid 48, or Xid 94 when contained / 95 when uncontained).
- Errors are counted for DRAM (the HBM/VRAM) and SRAM (on-chip caches, register files). On Ampere and newer, SRAM errors are split into parity vs SEC-DED protected and by unit (L2, SM, microcontroller, PCIe, other).

## Volatile vs aggregate counters

`nvidia-smi -q -d ECC` shows two timescales:

- **Volatile**: since the last driver load or GPU reset. On Linux the driver unloads when no client is active unless persistence mode is on, so volatile counts can reset each time a compute app starts. On Windows they reset once per boot. The default nvidia-smi table's "Volatile Uncorr. ECC" column is this counter for uncorrectable errors.
- **Aggregate**: lifetime of the GPU, stored in the infoROM.

Quick check of a node (should print nothing on a healthy node, because every counter is 0):

```bash
nvidia-smi -q | grep -i correctable | grep -v 0
```

The ML Engineering book's rule of thumb: more than 4 aggregate SRAM uncorrectable errors is usually a reason to RMA the GPU.

## Page retirement (pre-Ampere)

Older GPUs retire bad memory pages: after a DBE, or after multiple SBEs at the same address, the page is hidden from all allocations. Pages "pending" retirement are blacklisted at the next reboot and can still cause problems until then. The maximum retired memory is small (about 4 MiB in total), so it barely reduces usable memory.

## Row remapping (Ampere and newer: A100, H100, ...)

Ampere and newer GPUs replace a failing memory row with one of the spare rows each memory bank reserves. A row is remapped after one uncorrectable error or several correctable errors on the same row. The budget is much larger than page retirement (up to 512 remappings for the framebuffer, against 64 retirements before). The remap takes effect only after a GPU reset or reboot.

Read it per GPU:

```bash
nvidia-smi -q -d ROW_REMAPPER
nvidia-smi --query-remapped-rows=gpu_name,gpu_bus_id,remapped_rows.failure,remapped_rows.pending,remapped_rows.correctable,remapped_rows.uncorrectable --format=csv
```

How to read it:
- `correctable` / `uncorrectable`: rows already remapped after SBEs / after a DBE. Non-zero alone is not a reason to pull the GPU: the sparing worked.
- `pending: Yes`: a remap is waiting for a GPU reset. The running job is safe, but after an uncorrectable error the driver offlines that page immediately, so a job sized to fill all memory can start hitting OOM on this GPU while still fitting on a healthy one. Reset at a convenient time (`nvidia-smi -r -i <id>` with no processes on the GPU, or reboot).
- `failure: Yes`: a remap was attempted and failed. This means RMA (hardware replacement), not just a reset. A bank showing `None` in the "Bank Remap Availability Histogram" has no spare rows left.

Xid 63 ("row remapping recording event") means a row was marked for remapping; Xid 64 means remapping failed, and if it repeats after reboot for the same address the GPU should be replaced.

## What it means for jobs

- A job killed by "CUDA error: uncorrectable ECC error encountered" should be retried on another GPU or after the GPU is reset; check which GPU with `nvidia-smi -q -d ECC`.
- Repeated uncorrectable errors on one GPU: stop scheduling there and run diagnostics (`dcgmi diag -r 2` or `-r 3` on data center GPUs).
- ECC mode itself is changed with `nvidia-smi -e 0|1` and takes effect after a reboot; enabling ECC costs a few percent of memory.

## Sources

- ML Engineering book, "Troubleshooting NVIDIA GPUs" (Xid 63 example, ECC, row remapping health): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
- nvidia-smi manual page (ECC Errors, Page Retirement, Row Remapper), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVIDIA A100 memory error management / row remapping (original NVIDIA doc): https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/latest/row-remapping.html
