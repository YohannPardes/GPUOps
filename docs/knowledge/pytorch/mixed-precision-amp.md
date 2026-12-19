---
title: "Mixed precision training in PyTorch: torch.autocast, bf16 vs fp16, GradScaler"
kind: documentation
source: pytorch
url: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/amp_examples.md
license: "BSD-3-Clause (PyTorch docs), adapted"
retrieved: 2026-12-19
---

# Mixed precision training in PyTorch (AMP)

`torch.amp` runs some ops in lower precision (`torch.float16` or `torch.bfloat16`) and keeps others in `float32`. Linear layers and convolutions are much faster in lower precision on Tensor Cores; reductions often need float32's range. Autocast picks the dtype per op.

## bf16 vs fp16

- **bf16** (A100, H100, RTX 4090, RTX 5090 all support it): same exponent range as fp32, so gradients rarely underflow; **no GradScaler needed**. The usual choice for training on Ampere and newer GPUs.
- **fp16**: narrower range; small gradients flush to zero ("underflow"), so fp16 training uses `GradScaler` to scale the loss up before backward.

## bf16 training loop (no scaler)

```python
model = Net().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
for input, target in data:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(input)
        loss = loss_fn(output, target)
    loss.backward()  # backward outside autocast
    optimizer.step()
```

## fp16 training loop with GradScaler

```python
scaler = torch.amp.GradScaler("cuda")
for input, target in data:
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(input)
        loss = loss_fn(output, target)
    scaler.scale(loss).backward()  # scaled gradients
    scaler.step(optimizer)  # unscales; skips the step if grads contain inf/NaN
    scaler.update()  # adjusts the scale for the next iteration
```

- Backward passes under autocast are not recommended; backward ops run in the dtype autocast chose for the matching forward op.
- `torch.cuda.amp.autocast(...)` and `torch.cuda.amp.GradScaler(...)` are deprecated: use `torch.amp.autocast("cuda", ...)` / `torch.autocast(device_type="cuda", ...)` and `torch.amp.GradScaler("cuda", ...)`.

## Gradient clipping with a scaler

Call `scaler.unscale_(optimizer)` before `torch.nn.utils.clip_grad_norm_(...)`, otherwise you clip scaled gradients against an unscaled threshold. `unscale_` may be called only once per optimizer per `step`.

## Gradient accumulation with a scaler

Divide the loss by `iters_to_accumulate`, call `scaler.scale(loss).backward()` every micro-batch, and call `scaler.step(optimizer)`, `scaler.update()` and `optimizer.zero_grad()` only every `iters_to_accumulate` micro-batches. Keep the scale constant while gradients of one effective batch accumulate.

## Tensor Core tips

PyTorch's tuning guide: mixed precision on Tensor Cores gives up to 3x overall speedup on Volta and newer; set sizes (hidden sizes, vocabulary) to multiples of 8 so that matmuls map onto Tensor Cores. For fp32 code, allow TF32 matmuls (`torch.set_float32_matmul_precision("high")`) for a large speedup on Ampere and newer.

## AMP with torch.compile

When combining AMP with `torch.compile` and running backward outside autocast (the recommended pattern), PyTorch notes you should set `torch._functorch.config.backward_pass_autocast = "off"` for the compiled region, because the default `"same_as_forward"` assumes backward runs under the same autocast context.

## Multi-GPU

Autocast and GradScaler work unchanged with DDP at one GPU per process (the recommended setup). `DataParallel` propagates the autocast state to its worker threads. For DDP with several GPUs per process, which may run forward in side threads, apply autocast inside the model's `forward` method. GradScaler usage is the same in all cases.

## Sources

- PyTorch "Automatic Mixed Precision examples": https://github.com/pytorch/pytorch/blob/main/docs/source/notes/amp_examples.md
- PyTorch `torch.amp` docs: https://github.com/pytorch/pytorch/blob/main/docs/source/amp.md
- PyTorch performance tuning guide (BSD-3-Clause): https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
