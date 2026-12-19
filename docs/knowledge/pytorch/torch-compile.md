---
title: "torch.compile basics: modes, graph breaks, recompilation and when it pays off"
kind: documentation
source: pytorch
url: https://github.com/pytorch/tutorials/blob/main/intermediate_source/torch_compile_tutorial.py
license: "BSD-3-Clause (PyTorch tutorials), adapted; measurements and pitfalls adapted from the ML Engineering book (CC BY-SA 4.0); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# torch.compile basics

`torch.compile` (PyTorch 2.0 and later) JIT-compiles PyTorch code into optimized kernels with minimal code changes. It traces your Python code looking for PyTorch operations; code it cannot trace causes a **graph break**, which loses optimization but is not an error or silent incorrectness.

```python
model = MyModel().cuda()
compiled = torch.compile(model)  # default mode
compiled = torch.compile(model, mode="reduce-overhead")  # CUDA graphs: fewer kernel launches
compiled = torch.compile(model, mode="max-autotune")  # also searches Triton matmul variants; slow to compile
compiled = torch.compile(model, dynamic=True)  # for inputs whose shapes vary
```

It needs a C++ compiler on the machine (TorchInductor generates and compiles kernels).

## Where it helps

- **Element-wise ops and normalizations** (activations, RMSNorm/LayerNorm, residual adds, rotary embeddings) are memory-bandwidth-bound; fusing chains of them into one kernel is where most of the speedup comes from.
- **Large matmuls** already run near the hardware limit in cuBLAS; compile gains little there.
- **Launch-bound** workloads (small batches, low-latency inference decoding): `mode="reduce-overhead"` captures CUDA graphs and replays them, removing per-kernel launch overhead. It costs extra GPU memory and needs static shapes.

Measured on one B200 (ML Engineering book): a small Llama 3.2 1B step at sequence 512 got about 3-6x faster; a Llama 3.1 8B step at sequence 32K got about 1.22-1.26x faster, because it is dominated by large matmuls and attention.

## Compile time

The first step compiles: with a fresh cache about 20 s (1B) and 44 s (8B) in default mode, and 83 s / 200 s with `max-autotune` in those measurements. Compile pays off only after enough steps (hundreds for the small model in that example). For a model made of one block repeated n times, compiling the block instead of the whole model cuts compile time a lot.

## Pitfalls

- **Graph breaks**: data-dependent Python control flow, `.item()`, `print` and unsupported ops split the graph; each break is a fusion boundary. `torch.compile(model, fullgraph=True)` turns breaks into errors so you can find them.
- **Recompilation**: a compiled graph is specialized to input shapes; a new shape triggers recompilation, and after `torch._dynamo.config.recompile_limit` (8 by default) recompiles the function falls back to eager. Variable-length batches are the usual cause; use `dynamic=True` or pad to a few fixed shapes.
- See breaks and recompiles with:

```bash
TORCH_LOGS="graph_breaks,recompiles" python train.py
```

- With AMP, see the note on `backward_pass_autocast` in the mixed precision page.
- Use a recent PyTorch: the compiler improves a lot between releases.

## Sources

- PyTorch tutorial "Introduction to torch.compile": https://github.com/pytorch/tutorials/blob/main/intermediate_source/torch_compile_tutorial.py
- PyTorch performance tuning guide (fusion, CUDA graphs modes), BSD-3-Clause: https://github.com/pytorch/tutorials/blob/main/recipes_source/recipes/tuning_guide.py
- ML Engineering book, "torch.compile" (CC BY-SA 4.0): https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md
