# MXFP4 Quantization + FP4×FP4 GEMM on AMD MI355X

Submission for the AMD × GPU MODE Virtual Hackathon (April 2026),
targeting the `amd-mxfp4-mm` leaderboard.

**Result: ~15.5µs ranked score on MI355X**

## Problem

Given an activation matrix A in bf16 and a pre-quantized weight matrix B in FP4,
quantize A to MXFP4 and compute the FP4×FP4 GEMM as fast as possible.

The pipeline has two stages:
1. Quantize A from bf16 → MXFP4 with E8M0 block scaling
2. Run FP4×FP4 GEMM using AMD's ASM kernel via `gemm_a4w4_asm`

## Approach

### Fused quantization + scale shuffle kernel
Quantization and the E8M0 scale factor shuffle are fused into a single Triton
kernel, eliminating one kernel launch. The shuffle rewrites scale factors from
logical (row, col) order into the physical memory layout expected by the ASM
GEMM kernel.

### Per-shape tile selection
Tile configurations (32×128, 32×256, 64×128, 64×256) were swept across all
evaluation shapes. For shapes where a specific tile consistently beat
auto-selection, the result is hardcoded in `TILE_MAP`. Shapes where
auto-selection wins (M=4, M=64) are left as `""`.

### Hardcoded kernel names
`gemm_a4w4_asm` accepts an optional kernel name string. By constructing the
C++ mangled symbol name directly, config lookup overhead is bypassed at
dispatch time.

### Pre-cached buffers
Output buffers, scale buffers, and kernel configs are allocated once per
(M, K, N) shape and reused across calls, eliminating repeated allocation
overhead.

## Key file

`submission_hybrid.py` — single-file submission containing the fused Triton
kernel and `custom_kernel` entry point.

## Dependencies

- [aiter](https://github.com/ROCm/aiter)
- triton
- torch (ROCm build)

## Hardware

AMD Instinct MI355X
