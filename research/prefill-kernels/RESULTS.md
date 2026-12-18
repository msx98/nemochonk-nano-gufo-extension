# NemoChonk prefill component and grouped-MoE optimizations

Worktree: `/app/gufo/worktrees/ext-gdp` (branch `perf/ext-gdp`, base `44ceb45`).

## Scope

- `src/device_kernels.cu`: GDP recurrence (`gdp_chunk`), conv-batch (`conv_batch`),
  norm/L2 norm (`norm`, `norm_warp`), gated-RMS batch, read-norm, wide-write.
- `src/grouped_moe_kernels.cu`: MXFP4 grouped-MoE GEMM weight decode, shared-memory
  bank padding, and fused quantized epilogue.
- `tools/prefill_component_bench.cpp`: isolated GPU event timing harness for the above.
- `tools/prefill_kernel_test.cpp`: added host-reference coverage for all norm kinds and
  read-norm vector/scalar paths.
- `tools/grouped_moe_microbench.cpp`: optional B / mxfp8 argument for focused runs.

## Isolated component timings (ms per layer-equivalent call)

Baseline logs: `logs/baseline-{hip,cuda}.log`; final logs: `logs/after-final-{hip,cuda}.log`.
All runs were GPU-event timed with warmup on the rocbox APU.

| Kernel | HIP baseline | HIP final | Speedup | CUDA baseline | CUDA final | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| GDP recurrence B=1024 | 10.1164 | 5.8046 | 1.74x | 7.8499 | 2.1447 | 3.66x |
| conv width=3072 | 0.3679 | 0.0497 | 7.40x | 0.4669 | 0.0353 | 13.23x |
| conv width=9216 | 0.6269 | 0.3548 | 1.77x | 0.2973 | 0.0503 | 5.91x |
| conv width=4608 | 0.3808 | 0.0992 | 3.84x | 1.0764 | 0.0380 | 28.33x* |
| conv total | 1.3756 | 0.5037 | 2.73x | 1.8406 | 0.1236 | 14.89x* |
| norm L2 q 24576x128 | 0.1421 | 0.0281 | 5.06x | 0.0635 | 0.0133 | 4.77x |
| norm L2 k 73728x128 | 0.5527 | 0.3319 | 1.67x | 0.2221 | 0.0441 | 5.04x |
| norm L2 total | 0.6947 | 0.3599 | 1.93x | 0.2856 | 0.0574 | 4.98x |
| routed RMS 1024x768 | 0.0216 | 0.0125 | 1.73x | 0.0071 | 0.0051 | 1.39x |
| gated RMS 1024x24x64 | 0.1166 | 0.0543 | 2.15x | 0.0360 | 0.0205 | 1.76x |
| read-norm 1024x3072x3 | 0.4107 | 0.2373 | 1.73x | 0.0480 | 0.0238 | 2.02x |
| wide-write 1024x3072x3 | 0.4151 | 0.4229 | 0.98x | 0.1757 | 0.0759 | 2.31x |

`*` CUDA baseline conv width=4608 was anomalously slow (1.0764 ms, slower than width=9216);
even excluding that row the CUDA conv speedups are 5.9x-13.2x. HIP wide-write is memory
bound and final is within noise of baseline (+1.9%).

## Grouped MoE microbench (real shape E=512, topk=10, L=768, D=4096, mxfp8=1)

Baseline logs: `logs/baseline-grouped-{hip,cuda}.log`; final logs:
`logs/after-final-grouped-{hip,cuda}.log`.

| B | HIP baseline | HIP final | Speedup | CUDA baseline | CUDA final | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.1563 | 0.8230 | 1.40x | 2.0414 | 0.2929 | 6.97x |
| 16 | 11.4316 | 10.6747 | 1.07x | 2.8387 | 2.6224 | 1.08x |
| 64 | 29.5299 | 25.5502 | 1.16x | 35.5732* | 7.1147 | 5.00x* |
| 256 | 40.5843 | 33.1071 | 1.23x | 10.5825 | 9.7888 | 1.08x |
| 512 | 42.7746 | 35.9295 | 1.19x | 12.6551 | 10.2640 | 1.23x |
| 1024 | 55.9271 | 46.0666 | 1.21x | 20.4694 | 17.8191 | 1.15x |

`*` CUDA baseline B=64 was anomalously high compared with B=256/512; treat that ratio with
caution. Correctness output for all small/realshape cases is in
`logs/after-final-grouped-{hip,cuda}.log` and `logs/final-tests.log`.

## Validation

Final `logs/final-tests.log` records:

- `tools/t10_kernel_test.sh hip` and `cuda`: `ALL T10 KERNEL TESTS PASS`
  (conv_batch and GDP mix/state diff 0; gated RMS diff 2.38e-7).
- `tools/prefill_kernel_test.sh hip` and `cuda`: `ALL PREFILL KERNEL TESTS PASS`,
  including exact wide read/write, read-norm vector/scalar reference, and norm
  RMS/LayerNorm/L2 reference checks.
- `grouped-moe-bench-hip correctness` and `grouped-moe-bench-cuda correctness`:
  All 12 cases pass. MXFP4 cases have rel_l2 ~1e-7 or better (CUDA skewed realshape
  ~1.1e-4); non-mxfp8 cases ~3e-3 as in baseline.
- Libraries rebuilt with `NEMOCHONK_GPU_LIBDIR=$PWD/build sh tools/build-gpu-kernels.sh both`.

## Predicted chunk-level impact

Using the profile snapshot (ROCm chunk ~3.34 s; `moe_grouped` ~0.86-0.93 s across 22
layers; `gdp_recur` ~0.27 s; `gdp_conv` ~0.067 s; `gdp_norm` ~0.024 s; `read_write` ~0.29 s):

- HIP grouped-MoE ~1.21x at B=1024 implies ~0.16-0.22 s saved from the grouped-MoE portion.
- HIP GDP recurrence ~1.74x implies ~0.11 s saved; conv ~2.73x and norm ~1.93x imply
  modest additional savings (~0.04 s + ~0.01 s); read-norm ~1.73x helps part of read_write.
- Order-of-magnitude predicted ROCm chunk reduction: ~0.35-0.45 s (roughly 10-13% of the
  profiled chunk), dominated by grouped MoE and GDP recurrence. CUDA should benefit
  primarily from GDP and grouped-MoE at B>=256 (roughly 5-10% of the profiled CUDA chunk,
  depending on route skew and MoE share).

These predictions are component-derived; full-model validation was intentionally not run
in this task. Manager should validate on the target prefill/chunk harness under a quiet GPU
and confirm no contention or route-distribution sensitivity.
