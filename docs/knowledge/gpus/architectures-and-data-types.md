---
title: "NVIDIA GPU architectures, compute capability and data types (FP32, TF32, FP16, BF16, FP8, FP4)"
kind: documentation
source: ml-engineering
url: https://github.com/stas00/ml-engineering/blob/master/training/dtype.md
license: "CC BY-SA 4.0 (Stas Bekman, Machine Learning Engineering Open Book), adapted; plus facts from PyTorch source (BSD-3-Clause); this file is CC BY-SA 4.0"
retrieved: 2026-12-19
---

# NVIDIA GPU architectures, compute capability and data types

## Compute capability by architecture

The compute capability ("CC", also written `sm_XY`) identifies the GPU instruction set a CUDA binary must be compiled for. PyTorch's extension builder maps architecture names to compute capabilities like this:

| Architecture | Compute capability | GPUs in the GPUOps fleet |
| :-- | :-- | :-- |
| Ampere | 8.0, 8.6 | A100 80GB is 8.0 |
| Ada Lovelace | 8.9 | GeForce RTX 4090 |
| Hopper | 9.0 | H100 80GB |
| Blackwell | 10.0, 10.3 (data center), 12.0, 12.1 | GeForce RTX 5090 is 12.0 |

Consumer Blackwell (RTX 50 series, `sm_120`) has a different compute capability from data center Blackwell (B200, `sm_100`). Code compiled only for `sm_100` does not run on an RTX 5090 and the other way round, so a PyTorch wheel must list `sm_120` to support the RTX 5090.

Check a GPU's compute capability with:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
python -c "import torch; print(torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
```

`torch.cuda.get_arch_list()` shows which `sm_XX` the installed PyTorch was built for.

## Floating point formats used in ML

- **fp32**: 32 bits. The default PyTorch dtype; slowest on Tensor Cores.
- **tf32**: 19 bits, NVIDIA Ampere and newer. Used internally for fp32 matmuls when allowed; inputs/outputs stay fp32.
- **fp16**: 16 bits, narrow range. Needs loss/gradient scaling (`GradScaler`) to avoid underflow.
- **bf16**: 16 bits with the same exponent range as fp32. More stable than fp16 for LLM training and needs no gradient scaling. Default for most mixed-precision training (as of 2026).
- **fp8**: 8 bits (E4M3 and E5M2). Hardware support first on NVIDIA H100 (Hopper); the A100 has none.
- **fp6, fp4 (mxfp4, nvfp4)**: added with Blackwell; mostly inference formats.

Naming: in `float8_e4m3fn`, `e4` = 4 exponent bits, `m3` = 3 mantissa bits, `fn` = finite values only, NaN only at the outer range.

## How throughput scales with precision

On NVIDIA data center GPUs each halving of the element width roughly doubles dense Tensor Core throughput down to fp8. On a B200: tf32 1125, fp16/bf16 2250, fp8 4500 TFLOPS; fp6 runs at the same speed as fp8 (it saves memory, not compute); fp4 doubles again. Same pattern on the fleet's data center GPUs: A100 tf32 156 / bf16 312; H100 SXM tf32 494.5 / bf16 989 / fp8 1979.

## TF32 in PyTorch

- PyTorch exposes TF32 through `torch.backends.cuda.matmul.fp32_precision` and `torch.backends.cudnn.fp32_precision` (`"ieee"` = full fp32, `"tf32"` = allow TF32). Older code uses `torch.backends.cuda.matmul.allow_tf32` or `torch.set_float32_matmul_precision("high")`.
- `NVIDIA_TF32_OVERRIDE=0` disables TF32 globally across all kernels, overriding PyTorch settings.

## Sources

- ML Engineering book, "Tensor precision / Data types": https://github.com/stas00/ml-engineering/blob/master/training/dtype.md
- ML Engineering book, Accelerators chapter (TFLOPS table): https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
- PyTorch `torch/utils/cpp_extension.py` (named architectures): https://github.com/pytorch/pytorch/blob/main/torch/utils/cpp_extension.py
- PyTorch CUDA semantics, TF32 section (BSD-3-Clause): https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md
- PyTorch CUDA environment variables: https://github.com/pytorch/pytorch/blob/main/docs/source/cuda_environment_variables.md
