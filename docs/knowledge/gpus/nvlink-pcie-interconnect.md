---
title: "NVLink vs PCIe: how GPUs talk to each other and to the host"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/network/README.md
license: "CC BY-SA 4.0 (Stas Bekman, Machine Learning Engineering Open Book), adapted; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# NVLink vs PCIe: how GPUs talk to each other and to the host

Multi-GPU training (DDP, FSDP) moves gradients and parameters between GPUs every step, so the link between GPUs often decides how well a job scales.

## PCIe bandwidth by generation (x16 slot)

| PCIe generation | Per lane, per direction | x16 one direction | x16 duplex |
| :-- | --: | --: | --: |
| PCIe 4 | ~2.0 GB/s | 31 GB/s | 62 GB/s |
| PCIe 5 | ~4.0 GB/s | 63 GB/s | 126 GB/s |
| PCIe 6 | ~7.5 GB/s | 121 GB/s | 242 GB/s |

These are spec numbers. Measured on an 8x H200 node with PCIe 5 x16 per GPU, `nvbandwidth` reported about 55 GB/s host-to-device, around 88% of the spec. The GeForce RTX 4090 uses PCIe 4.0 x16 and the RTX 5090 PCIe 5.0 x16, and neither has NVLink, so all their GPU-to-GPU traffic goes over PCIe.

Check the negotiated PCIe link of each GPU (a card in a slower slot or behind a gen4 switch runs at the lower speed):

```bash
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current --format=csv
sudo dmesg | grep -i 'limited by'
```

## NVLink bandwidth by generation (per GPU)

| NVLink | Links | One direction | Duplex | GPUs |
| :-- | --: | --: | --: | :-- |
| NVLink 3 | 12 | 300 GB/s | 600 GB/s | A100 |
| NVLink 4 | 18 | 450 GB/s | 900 GB/s | H100, H200, GH200 |
| NVLink 5 | 18 | 900 GB/s | 1800 GB/s | B200 and other data center Blackwell |

Hopper nodes typically pair PCIe 5 with NVLink 4, so NVLink is roughly 7x faster than PCIe there. On HGX/DGX boards NVSwitch connects all 8 GPUs at full NVLink speed.

`nvidia-smi nvlink -s` reports the raw per-link signalling rate; summing it overshoots the advertised aggregate by about 6% (encoding overhead): an H100 lists 18 links at 26.5625 GB/s, about 478 GB/s, against the advertised 450 GB/s.

## Seeing the topology: nvidia-smi topo -m

```bash
nvidia-smi topo -m
```

prints a matrix of how each pair of GPUs (and RDMA NICs) is connected, plus each GPU's CPU and NUMA affinity. Legend, from the nvidia-smi manual:

- `NV#`: a bonded set of # NVLinks (fastest).
- `PIX`: through a single PCIe switch.
- `PXB`: through several PCIe switches, without crossing the PCIe host bridge.
- `PHB`: through PCIe and a PCIe host bridge (typically the CPU).
- `NODE`: through PCIe and the interconnect between PCIe host bridges within one NUMA node.
- `SYS`: through PCIe and the interconnect between NUMA nodes (e.g. QPI/UPI), the slowest path.

`nvidia-smi topo -mp` shows only the PCIe paths, without NVLink.

## NVLink health checks

```bash
nvidia-smi nvlink --status   # current speed of each link
nvidia-smi nvlink -e         # replay, recovery and CRC error counters per link
```

Rising error counters point to a bad link; Xid 74 is the NVLink error Xid (see the Xid page).

## Sources

- ML Engineering book, Networking chapter: https://github.com/stas00/ml-engineering/blob/master/network/README.md
- nvidia-smi manual page, Topology section (driver 620.73.04): https://docs.nvidia.com/deploy/nvidia-smi/index.html
- ML Engineering book, NVIDIA troubleshooting (nvlink commands, PCIe check): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
