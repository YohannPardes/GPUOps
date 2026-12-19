---
title: "NVIDIA Xid errors: what common Xids (13, 31, 43, 45, 48, 61, 62, 63, 64, 74, 79, 92, 94, 95, 119, 154) mean and what to do"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/xid-errors/index.html
license: "Xid names from NVIDIA open-gpu-kernel-modules nverror.h (MIT); guidance adapted from the ML Engineering book (CC BY-SA 4.0); NVIDIA docs summarized in our own words. This file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# NVIDIA Xid errors

An **Xid** is an error report from the NVIDIA kernel driver: a number identifying which kind of GPU error the driver caught. Some Xids are hardware faults, some are driver problems and many are caused by the application (bad memory access in a kernel). A GPU that logs a correctable error and keeps running usually needs no action; an Xid that coincides with a job crash needs triage.

## Where to find Xid messages

Linux kernel log lines look like:

```
NVRM: Xid (PCI:0000:10:1c): 63, pid=1896, Row Remapper: New row marked for remapping, reset gpu to activate.
```

The format is `NVRM: Xid (PCI:<bus id>): <Xid number>, pid=<process>, <details>`. Find them with:

```bash
sudo dmesg -T | grep Xid
sudo grep Xid /var/log/syslog
```

Other ways: `nvidia-smi -q -l` prints Xid events during its sleep interval on Linux; NVML delivers them as `nvmlEventTypeXidCriticalError` events (event data = Xid number), which is how monitoring tools such as GPUOps can catch them programmatically; and the `GPU Recovery Action` field of `nvidia-smi -q` tells what the driver says is needed to clear a fault.

## Common Xids

Names are the driver's own constants from `nverror.h` in NVIDIA's open GPU kernel modules. "Typical cause" and "what to do" combine NVIDIA's guidance as quoted by the ML Engineering book with general triage practice; NVIDIA's Xid catalog has the authoritative per-Xid actions.

| Xid | Driver name | Typical cause | What to do |
| --: | :-- | :-- | :-- |
| 13 | GR_EXCEPTION (graphics engine exception) | Usually an application bug, e.g. out-of-bounds memory access in a CUDA kernel. | Check the application; NVIDIA's first recommendation for 13 and 31 is Compute Sanitizer `memcheck`. Restart the app. |
| 31 | FIFO_ERROR_MMU_ERR_FLT (GPU memory page fault) | Usually an application bug: a kernel touched an invalid GPU virtual address (can also be an allocator use-after-free). | Same as 13: `compute-sanitizer --tool memcheck`, `CUDA_LAUNCH_BLOCKING=1` for a precise traceback. Not normally a hardware fault. |
| 43 | RESETCHANNEL_VERIF_ERROR | The driver stopped a GPU channel, typically after the application faulted. | Usually follows an application error; restart the application. |
| 45 | PREEMPTIVE_REMOVAL | The driver removed a channel, typically as cleanup after an earlier error or because the process was killed. | Look at the Xids logged just before it; on its own it is usually a consequence, not a cause. |
| 48 | GPU_ECC_DBE (double-bit ECC error) | Uncorrectable memory error. The application using that memory is hit. | NVIDIA's debug guidance: if followed by Xid 63 or 64, drain the node, let work finish, then reset the GPU; otherwise gather more data with field diagnostics. Reset with `nvidia-smi -r`. |
| 61 | PMU_BREAKPOINT | Internal micro-controller (PMU) breakpoint, a driver/firmware condition. | Note it; if repeated or with a hang, collect `nvidia-bug-report.sh`, update the driver, reset the GPU. |
| 62 | PMU_HALT_ERROR | Internal micro-controller halted. | Usually needs a GPU reset or reboot; collect a bug report if it recurs. |
| 63 | INFOROM_PAGE_RETIREMENT_EVENT | ECC page retirement or row-remapping recording event. Causes: hardware error, driver error or framebuffer corruption. | A bad memory row was marked for remapping; it takes effect after a GPU reset or reboot. Plan a reset. See the ECC page. |
| 64 | INFOROM_PAGE_RETIREMENT_FAILURE | Page retirement or row remapping failed. | If it repeats after reboot for the same address, the GPU needs an RMA (replacement). |
| 74 | NVLINK_ERROR | NVLink error (link training, CRC, replay). | Check `nvidia-smi nvlink -e` counters; reset the GPUs on that link; persistent errors mean hardware service. |
| 79 | GPU_HAS_FALLEN_OFF_THE_BUS | The GPU stopped responding on PCIe; the driver lost it. NVML calls then return "GPU is lost". | All work on that GPU is lost. Reboot (or power-cycle) the node; check PCIe seating, power cables, PSU and temperature; repeated occurrences mean hardware service. |
| 92 | EXCESSIVE_SBE_INTERRUPTS | Too many correctable single-bit ECC errors. | Memory degrading; watch ECC and row-remap counters; plan a reset. |
| 94 | CONTAINED_ERROR (contained ECC error) | Uncorrectable memory error that the hardware contained to the affected application. | NVIDIA: the application that hit the error must be restarted; other applications can keep running until a convenient time to reboot for row remapping. |
| 95 | UNCONTAINED_ERROR | Uncorrectable error that could not be contained. | All applications on the GPU are affected; reset the GPU (or reboot) before reuse. |
| 119 | GSP_RPC_TIMEOUT | The GPU System Processor (GSP firmware) did not answer the driver in time. | Often needs a GPU reset or reboot; update the driver; collect a bug report if it recurs. |
| 120 | GSP_ERROR | Error reported by the GSP firmware. | As for 119. |
| 154 | GPU_RECOVERY_ACTION_CHANGED | The driver changed the GPU's recovery action. | Read `GPU Recovery Action` in `nvidia-smi -q` and do what it says (Reset, Reboot, Drain and Reset, ...). |

Other numbers in the same header include 32 PBDMA_ERROR, 58 FB_MEMORY_ERROR, 69 GR_CLASS_ERROR, 80 PBDMA_PUSHBUFFER_CRC_MISMATCH, 137 NVLINK_PRIV_ERR, 140 UNRECOVERABLE_ECC_ERROR_ESCAPE, 143 GPU_INIT_ERROR, 144-150 NVLink unit errors (NVLINK_SAW_ERROR ... NVLINK_MSE_ERROR), 171 UNCORRECTABLE_DRAM_ERROR, 172 UNCORRECTABLE_SRAM_ERROR.

## Triage rules of thumb

1. **Is it the application?** Xid 13, 31, 43 and 45 together with a crashing process usually point to the code (bad kernel, illegal memory access). Reproduce with `CUDA_LAUNCH_BLOCKING=1` or under `compute-sanitizer`. Other jobs on the same GPU keep working.
2. **Is it memory?** Xid 48, 63, 64, 92, 94, 95: read `nvidia-smi -q -d ECC,ROW_REMAPPER` (see the ECC page). Pending remaps need a GPU reset.
3. **Is the GPU gone?** Xid 79 or nvidia-smi return code 15 ("GPU has fallen off the bus"): the node needs a reboot; recurring means hardware.
4. **What does the driver want?** `nvidia-smi -q` -> `GPU Recovery Action`: None, Reset (`nvidia-smi -r`), Reboot, Drain P2P, Drain and Reset (stop scheduling, let jobs finish, then reset), Bus Reset (`nvidia-smi -r bus`), System Reboot.
5. Before filing a hardware report or RMA, run `dcgmi diag -r 2` (or `-r 3`) where DCGM is available, and `nvidia-bug-report.sh`.

## Sources

- NVIDIA Xid catalog (authoritative per-Xid descriptions and actions; not reachable from the research environment): https://docs.nvidia.com/deploy/xid-errors/index.html
- NVIDIA GPU debug guidelines (Xid 48 followed by 63/64; seen via web search, not fetched): https://docs.nvidia.com/deploy/gpu-debug-guidelines/
- Xid numbers and names: NVIDIA open-gpu-kernel-modules, `src/common/sdk/nvidia/inc/nverror.h` (MIT): https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/nverror.h
- ML Engineering book, "Troubleshooting NVIDIA GPUs" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
- nvidia-smi manual page (GPU Recovery Action, return codes), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
