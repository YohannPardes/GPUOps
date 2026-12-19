---
title: "Comparing the fleet GPUs (RTX 5090, RTX 4090, A100 80GB, H100 80GB) and choosing one for a model"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
license: "CC BY-SA 4.0 (Stas Bekman, Machine Learning Engineering Open Book), adapted; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Comparing the fleet GPUs and choosing one for a model

GPUOps manages four GPU models (from `fleet.yaml`): GeForce RTX 5090 (32 GB, 575 W), GeForce RTX 4090 (24 GB, 450 W), A100 80GB (400 W) and H100 80GB (700 W). This page compares them and explains how to estimate whether a model fits.

## Side-by-side comparison

| | RTX 5090 | RTX 4090 | A100 80GB SXM | H100 80GB SXM |
| :-- | :-- | :-- | :-- | :-- |
| Architecture | Blackwell (consumer) | Ada Lovelace | Ampere | Hopper |
| Compute capability | 12.0 | 8.9 | 8.0 | 9.0 |
| VRAM | 32 GB GDDR7 | 24 GB GDDR6X | 80 GB HBM2e | 80 GB HBM3 |
| Memory bandwidth | ~1.79 TB/s | ~1.0 TB/s | 2.0 TB/s | 3.35 TB/s |
| Power limit (fleet.yaml) | 575 W | 450 W | 400 W | 700 W |
| Dense BF16 Tensor TFLOPS | not sourced | not sourced | 312 | 989 |
| FP8 | not sourced here | not sourced here | no | yes (1979 TFLOPS dense) |
| NVLink | no (PCIe 5.0) | no (PCIe 4.0) | NVLink 3, 600 GB/s duplex | NVLink 4, 900 GB/s duplex |
| MIG | no | no | yes | yes |
| ECC on VRAM | limited reporting | limited reporting | yes, with row remapping | yes, with row remapping |

Notes: the consumer-card bandwidth figures come from public spec listings (see the per-GPU pages). The A100/H100 numbers are the SXM variants; the PCIe variants have less bandwidth and, for the H100, less compute. FP8 support and Tensor Core TFLOPS of the consumer cards are not covered by the sources we fetched, so check NVIDIA documentation before relying on them. Data center GPUs are usually rented in the cloud; the consumer cards are the ones you own.

## How much memory does a model need?

Rules of thumb from the ML Engineering book's "Anatomy of Model's Memory Usage":

- **Inference, weights only**: parameters x bytes per element. 2 bytes for bf16/fp16, 1 byte for fp8/int8, 4 bytes for fp32. Example: 7B parameters in bf16 = 14 GB; 13B = 26 GB; 70B = 140 GB.
- **Inference extras**: the CUDA context and preloaded kernels (about 0.5-2 GiB, depending on GPU and PyTorch version), the KV cache for LLMs (grows with batch size x sequence length), and temporary activations.
- **Training with mixed precision and AdamW**: about **18 bytes per parameter** plus activations and temporary buffers:
  - weights: 6 bytes/param (fp32 master copy + bf16/fp16 copy)
  - AdamW optimizer states: 8 bytes/param (two fp32 states)
  - gradients: 4 bytes/param (fp32)
- **Activations** grow with batch size, sequence length, hidden size and number of layers; they are why a model that fits at batch size 1 can OOM at batch size 8.
- Distributed training (`torch.distributed` / NCCL) takes roughly another 1-2 GiB per GPU that the PyTorch memory profiler does not show.

GPUOps itself keeps `vram_reserve_gb` (2 GB by default) free on every GPU, so the usable budget is the card's VRAM minus that reserve.

## Worked examples

- 7B model, bf16 inference: about 14 GB of weights. Fits on RTX 4090 (24 GB) and RTX 5090 (32 GB) with room for a moderate KV cache; trivially on A100/H100 80GB.
- 13B model, bf16 inference: about 26 GB. Too big for an RTX 4090 without quantization; tight on an RTX 5090 (32 GB minus overhead and reserve); comfortable on an 80 GB card.
- 7B model, full fine-tuning with AdamW mixed precision: about 7B x 18 = 126 GB before activations. Does not fit on any single GPU in the fleet; use FSDP across several GPUs, an 8-bit optimizer (2 bytes/param instead of 8), LoRA, or offloading.
- 1B model, full training: about 18 GB plus activations. Fits on the RTX 5090 at modest batch sizes, on the RTX 4090 only with small batches or gradient checkpointing.

## Choosing between them

- Memory-bound (big model, long sequences): the 80 GB A100/H100 are the only single-GPU option above 32 GB.
- Throughput for BF16 training at scale: the H100 has about 3x the A100's dense BF16 peak, plus FP8.
- Multi-GPU jobs that communicate a lot (DDP/FSDP): data center GPUs with NVLink; GeForce cards communicate over PCIe only.
- Small or medium jobs on hardware you own: the RTX 5090 (32 GB) is the largest local card; the RTX 4090 (24 GB) for smaller jobs.
- Bigger cloud GPUs only help when the model itself cannot fit; an OOM caused by too large a batch size is fixed by a smaller batch, gradient accumulation or checkpointing, not by renting.

## Sources

- ML Engineering book, performance chapter (memory anatomy, 18 bytes/param, CUDA kernel and torch.distributed overhead): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
- ML Engineering book, Accelerators chapter (TFLOPS, memory, power tables): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
- Hugging Face Transformers "GPU memory usage" (Apache-2.0): https://github.com/huggingface/transformers/blob/main/docs/source/en/model_memory_anatomy.md
