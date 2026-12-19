---
title: "Fitting bigger models and batches: gradient checkpointing, gradient accumulation and batch size tuning"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/torch/utils/checkpoint.py
license: "BSD-3-Clause (PyTorch docs/docstrings), adapted; batch size guidance adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# Gradient checkpointing, gradient accumulation and batch size tuning

## Gradient (activation) checkpointing

Activation checkpointing trades compute for memory. Normally tensors computed in the forward pass stay alive until backward needs them. With `torch.utils.checkpoint.checkpoint`, tensors produced inside the checkpointed function are **not** kept; only its inputs are, and the function is re-run during backward to recompute what is needed.

```python
from torch.utils.checkpoint import checkpoint


class Block(torch.nn.Module):
    def forward(self, x):
        return self.mlp(self.attn(x))


class Model(torch.nn.Module):
    def forward(self, x):
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False)  # pass use_reentrant explicitly
        return self.head(x)
```

- Pass `use_reentrant` explicitly; PyTorch recommends `use_reentrant=False`. The non-reentrant variant stops recomputation once the needed activations exist, records the autograd graph, supports all backward APIs, and does not require inputs with `requires_grad=True`.
- The checkpointed function must behave the same in forward and in the recomputation; dependence on global state can give errors or silently wrong gradients. RNG state is stashed and restored by default (`preserve_rng_state=True`) so dropout matches.
- Choose targets carefully: the best candidates have large outputs and cheap recomputation (activation functions, up/down-sampling, small matrix-vector ops). Checkpointing whole transformer blocks is the common choice.
- Hugging Face Transformers models: `model.gradient_checkpointing_enable()`, or `--gradient_checkpointing 1` with the Trainer.
- Cost: typically about 20-25% lower throughput (recent papers report up to 30-40%), but the freed memory often allows 2-4x the batch size, which can improve overall throughput.
- Gradient checkpointing is for training only; it does nothing for inference.

## Gradient accumulation

Run several micro-batches forward and backward, summing gradients, and step the optimizer once:

```python
accum = 4
optimizer.zero_grad(set_to_none=True)
for i, (x, y) in enumerate(loader):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y) / accum  # average over the effective batch
    loss.backward()
    if (i + 1) % accum == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

- Effective (global) batch size = micro-batch size x accumulation steps x number of data-parallel GPUs.
- It reduces memory per step but not the work; fewer optimizer steps and, with DDP, fewer all-reduces make it slightly faster (20-30% speedups were reported when increasing accumulation steps).
- With DDP, wrap the first N-1 micro-batches in `with model.no_sync():` so gradients are all-reduced only on the last one.
- With fp16 and `GradScaler`, scale every micro-batch but only call `scaler.step` / `scaler.update` on the last one (see the mixed precision page).

## Tuning the batch size

- Micro-batch size (MBS) = samples per GPU per forward; global batch size (GBS) = MBS x data-parallel degree (x accumulation steps).
- Make the micro-batch as large as fits with a bit of headroom. If 8 OOMs but 7 fits, use 7 rather than 4: batch size alignment matters little for speed because the batch dimension is usually flattened with the sequence dimension; hidden size and sequence length should be multiples of 64 or more.
- Find the limit empirically: double the batch until OOM, then binary-search down, and keep a margin for longer sequences or other processes (and the GPUOps VRAM reserve).
- If the desired global batch does not fit, keep it with gradient accumulation instead of changing training hyperparameters.

## Sources

- PyTorch `torch/utils/checkpoint.py` docstring: https://github.com/pytorch/pytorch/blob/main/torch/utils/checkpoint.py
- PyTorch performance tuning guide (checkpoint targets, DDP `no_sync`), BSD-3-Clause: https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
- PyTorch AMP examples (accumulation with GradScaler): https://github.com/pytorch/pytorch/blob/main/docs/source/notes/amp_examples.md
- ML Engineering book, "Batch sizes", "Gradient Accumulation", "Gradient Checkpointing" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
