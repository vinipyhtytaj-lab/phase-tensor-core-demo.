# PHASE — Tensor Core precision-loss experiment

A minimal CUDA research demonstration of using deliberate accumulator precision loss to encode an exact **bounded** similarity score. It compares four integer features in the range 0–11.

## Method

The CPU reference calculates `11 - max(abs(x[i] - p[i]))`. The CUDA experiment encodes eight candidate sums as opposite-signed products in a 16×16 FP16 matrix multiply-accumulate (`wmma::mma_sync`), then attempts to read the score from the surviving accumulator bits. In exact arithmetic the products would cancel; the numerical hypothesis depends on how the hardware aligns and truncates intermediate values.

The example tests 16,384 comparisons and covers all 12 possible score levels. It checks the raw FP16 pattern against the numerical model and the decoded score against an independent CPU integer reference. A disagreement produces a nonzero exit code; there is no silent fallback to the CPU.

## Run on a CUDA-capable NVIDIA GPU

Requires the CUDA Toolkit, a supported NVIDIA GPU with FP16 Tensor Cores, and a compatible driver. Select the architecture matching your GPU if your version of `nvcc` does not support `-arch=native`.

```sh
nvcc -O2 -std=c++17 -arch=native phase_demo.cu -o phase_demo
./phase_demo
```

Windows: run the same `nvcc` command from a CUDA-enabled developer prompt, with `-o phase_demo.exe`, then `phase_demo.exe`.

## Run only the mathematical model (without CUDA)

```sh
g++ -std=c++17 -O2 -x c++ phase_demo.cu -o phase_model
./phase_model --model
```

Expected CPU model summary:

```text
CPU MODEL (not hardware evidence): 16384 comparisons, 0 mismatches, 12/12 expected score levels
Example: expected 9, decoded 9
```

This is a numerical-model result, **not** evidence that the hardware behaves this way. The WMMA path requires independent compilation and execution on a real GPU. CUDA does not promise a specific accumulation order or rounding behavior for these operations; different implementations may fail the test. This intentionally simple demonstration uses CPU-side preparation and does not reproduce the separate optimized benchmark or establish speed, energy savings, portability, or scientific novelty.

## Research background

- Fasi et al., *Numerical behavior of NVIDIA tensor cores* (2021): https://doi.org/10.7717/peerj-cs.330
- NVIDIA PTX ISA, matrix multiply-accumulate instructions: https://docs.nvidia.com/cuda/parallel-thread-execution/
