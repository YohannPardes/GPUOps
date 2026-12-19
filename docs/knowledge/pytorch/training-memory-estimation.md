---
title: "Estimating GPU memory for training: weights, gradients, optimizer states, activations"
kind: documentation
source: huggingface
url: https://github.com/huggingface/transformers/blob/main/docs/source/en/model_memory_anatomy.md
license: "Apache-2.0 (Hugging Face Transformers docs) and CC BY-SA 4.0 (ML Engineering book), adapted; this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Estimating GPU memory for training

Training needs far more memory than loading the model. Hugging Face's guide gives an example: training a 4B-parameter model in mixed precision at batch size 16 needs roughly 85 GB of GPU memory.

## Per-parameter cost (mixed precision with AdamW)

| Component | Bytes per parameter | Notes |
| :-- | --: | :-- |
| Weights | 6 | fp32 master copy (4) + fp16/bf16 copy for forward/backward (2) |
| Optimizer states (Adam/AdamW) | 8 | fp32 momentum (4) + fp32 variance (4) |
| Gradients | 4 | fp32 |
| **Total** | **18** | plus activations and temporary buffers |

Variants:
- Pure fp32 training: weights 4 bytes/param.
- SGD with momentum, Lion, Adafactor: about 4 bytes/param of optimizer state; AdamW in bf16 (`AnyPrecisionAdamW`): 4 bytes; 8-bit AdamW (bitsandbytes): 2 bytes.
- Gradients are 2 bytes/param in non-mixed half precision and in some mixed-precision frameworks.
- Inference only: weights alone (2 bytes/param in bf16) plus KV cache and activations; no gradients or optimizer states.

Quick estimates (18 bytes/param, before activations): 1B params = 18 GB; 3B = 54 GB; 7B = 126 GB; 13B = 234 GB.

## Activations

Activations from the forward pass are cached for the backward pass. They scale with **batch size x sequence length x hidden size x number of layers**, which is why a model that fits can still OOM when the batch or sequence grows. Rough per-GPU breakdown from the ML Engineering book:

- activation working memory: `dtype_size * num_hidden_state_copies * batch * seqlen * hidden_size`, where the number of hidden-state copies per layer is typically 20-50 depending on the architecture;
- activation checkpoint memory: `dtype_size * num_layers * batch * seqlen * hidden_size`;
- logits: `4 * batch * seqlen * vocab_size` (fp32).

Example: one `hidden_states` tensor of Llama-3-8B (hidden 4096) at batch 1 and sequence 32768 in bf16 is `2 * 1 * 32768 * 4096 bytes = 0.25 GiB`. Attention score matrices grow with the **square** of the sequence length unless a memory-efficient attention kernel (FlashAttention / SDPA) is used.

## Temporary buffers and other overhead

- Ops such as softmax and matmul create short-lived temporaries; one big op can spike memory and OOM.
- Beam search keeps multiple outputs; large-vocabulary embedding tables are big.
- CUDA context and kernels: about 0.5-2 GiB, not visible to the PyTorch profiler.
- `torch.distributed` / NCCL: about 1-2 GiB per GPU more.
- GPUOps keeps `vram_reserve_gb` (2 GB default) free on each GPU.

## Ways to cut training memory

| Technique | What it saves | Cost |
| :-- | :-- | :-- |
| bf16/fp16 mixed precision (autocast) | activations in half precision | little; often faster on Tensor Cores |
| Gradient checkpointing | most activation memory | roughly 20-25% lower throughput (up to 30-40% reported) |
| Gradient accumulation | lets you use a small micro-batch with the same effective batch | more steps per update |
| 8-bit or lighter optimizers | 8 -> 2 bytes/param of optimizer state | may affect convergence |
| FSDP / ZeRO sharding | shards weights, grads, optimizer states across GPUs | communication |
| LoRA / parameter-efficient fine-tuning | gradients and optimizer states only for small adapters | different training method |
| CPU offload (optimizer, activation checkpoints) | GPU memory | PCIe traffic, CPU RAM |

## Measure, don't guess

Run a few steps at the target batch size and read `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`; add the CUDA context and the GPUOps reserve to compare with the card's VRAM (RTX 4090 24 GB, RTX 5090 32 GB, A100/H100 80 GB).

## Sources

- Hugging Face Transformers, "GPU memory usage" (Apache-2.0): https://github.com/huggingface/transformers/blob/main/docs/source/en/model_memory_anatomy.md
- ML Engineering book, "Anatomy of Model's Memory Usage", "Gradient Checkpointing", "Memory-efficient optimizers" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
