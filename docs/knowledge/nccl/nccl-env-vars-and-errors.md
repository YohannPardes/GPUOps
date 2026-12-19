---
title: "NCCL for PyTorch multi-GPU jobs: debug environment variables, timeouts, hangs and common errors"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md
license: "BSD-3-Clause (PyTorch docs), adapted; hang debugging adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# NCCL for PyTorch multi-GPU jobs

NCCL (NVIDIA Collective Communications Library) implements all-reduce, all-gather, reduce-scatter and the other collectives between GPUs over NVLink, PCIe, shared memory or the network. PyTorch's `nccl` backend uses it for DDP and FSDP on NVIDIA GPUs.

## NCCL's own debug and tuning variables

- `NCCL_DEBUG=INFO`: prints NCCL initialization info and an explicit warning on failure. Start here for any NCCL error or hang.
- `NCCL_DEBUG_SUBSYS=COLL`: logs collective calls; helps with hangs caused by mismatched collective types or message sizes. `NCCL_DEBUG_SUBSYS=GRAPH` shows the topology detection result; `INIT,TUNING` shows which algorithm (Ring, Tree, NVLS) and protocol NCCL chose per message size.
- `NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log`: writes NCCL logs to per-host, per-process files instead of stdout.
- `NCCL_SOCKET_IFNAME=eth0`: choose the network interface when auto-detection picks the wrong one (Gloo: `GLOO_SOCKET_IFNAME`). On a single machine, `NCCL_SOCKET_IFNAME=lo` is a quick test.
- `NCCL_SOCKET_NTHREADS`, `NCCL_NSOCKS_PERTHREAD`: socket bandwidth tuning on Ethernet systems (pre-tuned for some clouds).
- `NCCL_P2P_DISABLE=1`: disables direct GPU peer-to-peer transfers. The documented fallback order is P2P, then shared memory (SHM), then network; `NCCL_SHM_DISABLE=1` also disables SHM. Useful to test whether P2P over PCIe/NVLink is the problem, at a performance cost.
- `NCCL_ALGO=Ring` or `Tree`: force an algorithm, mainly to compare performance or exclude one.
- `NCCL_NVLS_ENABLE=0`: disable NVLink SHARP (NVLS) on NVSwitch systems.

The full list is on NVIDIA's NCCL environment variables page.

## PyTorch-side variables

- `TORCH_DISTRIBUTED_DEBUG=INFO` or `DETAIL` (with `TORCH_CPP_LOG_LEVEL=INFO`): extra logging and collective consistency checks. `DETAIL` checks every collective for mismatches across ranks and reports the root cause; add `TORCH_SHOW_CPP_STACKTRACES=1` for full call stacks on desync.
- `TORCH_NCCL_DESYNC_DEBUG=1`: when the watchdog times out, report which rank and which collective fell out of step.
- Flight recorder: `TORCH_FR_BUFFER_SIZE=2000` records recent collectives with stack traces; `TORCH_NCCL_DUMP_ON_TIMEOUT=1` and `TORCH_FR_DUMP_TEMP_FILE=/tmp/fr` dump one file per rank on timeout. Before PyTorch 2.9 the buffer and file variables were named `TORCH_NCCL_TRACE_BUFFER_SIZE` and `TORCH_NCCL_DEBUG_INFO_TEMP_FILE` (old names still work with a warning). These apply to the classic `nccl` process group, not to the newer `nccl2` implementation (PyTorch 2.14+).
- `TORCH_NCCL_USE_COMM_NONBLOCKING=1`: non-blocking NCCL error handling.

## Timeouts and the watchdog

PyTorch's ProcessGroupNCCL runs a watchdog. If a collective does not finish within the process group timeout (default 10 minutes for NCCL; set `timeout=timedelta(...)` in `init_process_group`), it takes the job down with messages like:

```
[Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=2, OpType=ALLREDUCE, NumelIn=4, NumelOut=4, Timeout(ms)=8000) ran for 8097 milliseconds before timing out.
```

```
Some NCCL operations have failed or timed out. Due to the asynchronous nature of CUDA kernels, subsequent GPU operations might run on corrupted/incomplete data. To avoid this inconsistency, we are taking the entire process down.
```

A timeout means at least one rank did not join the collective. Usual reasons: that rank crashed earlier (look for an OOM, exception or Xid in its log), it is much slower (straggler GPU, slow data loading), or the code issues different collectives on different ranks (for example an extra `all_reduce` inside `if rank == 0`). With `TORCH_NCCL_DESYNC_DEBUG=1` the report names the culprit, e.g. "[1] finished collective #2, but didn't join collective #3", plus the stack trace of the stuck call. Lower the timeout while debugging so reports arrive quickly, then restore it.

## Diagnosing hangs step by step

1. Run with `NCCL_DEBUG=INFO` and read which interface and transport NCCL picked (e.g. `NET/Socket : Using [0]enp67s0:192.168.50.21`). Is that interface firewalled or the wrong one? Try `NCCL_SOCKET_IFNAME`.
2. Isolate GPUs: run on subsets (`CUDA_VISIBLE_DEVICES=0,1`, then `2,3`) to find a bad GPU or link.
3. Use `py-spy dump --pid <pid>` on each rank to see where each process waits.
4. Enable the desync report and flight recorder (above) to find the mismatched collective.
5. Check hardware: `nvidia-smi topo -m`, `nvidia-smi nvlink -e`, `dmesg | grep Xid`.
6. On some older stacks `CUDA_LAUNCH_BLOCKING=1` changed hang behaviour (NCCL 2.14.3 with PyTorch 1.13 hung with it; fixed in NCCL 2.17+).

## Common problems

- **Hang or timeout at the first collective**: networking or interface selection (multi-node), firewall, or a rank that never started. Check `MASTER_ADDR`/`MASTER_PORT` and that every rank reaches `init_process_group`.
- **NCCL error at init or first collective**: run with `NCCL_DEBUG=INFO` (and `NCCL_DEBUG_SUBSYS=INIT,GRAPH`) to see the underlying cause. In containers, NVIDIA's own example for framework containers passes `--shm-size=1g --ulimit memlock=-1`, because Docker's default shared memory is small.
- **OOM right after init**: NCCL takes extra GPU memory (about 1-2 GiB per GPU in measurements). Passing `device_id` to `init_process_group` moves that allocation from the first barrier to init.
- **Collective mismatch**: different shapes or ops on different ranks; `TORCH_DISTRIBUTED_DEBUG=DETAIL` reports it.

## Sources

- PyTorch `torch.distributed` docs (backends, NCCL environment variables, TORCH_DISTRIBUTED_DEBUG): https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md
- PyTorch CUDA environment variables: https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
- ML Engineering book, "Diagnosing NCCL collective hangs", "Network-level hanging", "Isolate problematic GPUs", "Dealing with Async CUDA bugs" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/debug/pytorch.md
- ML Engineering book, Networking chapter (NCCL_ALGO, NVLS, P2P/SHM fallback; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/network/README.md
- ML Engineering book, performance chapter (torch.distributed memory usage; CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
- Microsoft WSL docs, NVIDIA container example flags (CC BY 4.0): https://github.com/MicrosoftDocs/WSL/blob/main/WSL/tutorials/gpu-compute.md
- NVIDIA NCCL environment variables (official, not fetched): https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
