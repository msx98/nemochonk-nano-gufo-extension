# MTP batch verification / replay optimization

## Scope
Worktree `/app/gufo/worktrees/ext-mtp`, branch `perf/ext-mtp` (base `44ceb45`).

Changes:
- `src/device_kernels.{hpp,cu}`: add `Op::kGemvBatch` with templated `gemv_batch_opt<B>` (B=1..8) for BF16 weights + float input, row-major `[B, rows]` output, vectorized `uint4` loads when `cols % 8 == 0` and 16B aligned. Vectorize `expert<Down>` E2M1 decode with `uint4` loads per 32-weight group when `cols % 32 == 0` and 16B aligned.
- `src/forward.cpp`: route ROCm `ForwardModel::Gemm` for B<=8 through `kGemvBatch` instead of BF16 cast + GEMM; keep CUDA on cublas GEMM. For `MoeBatch`, use grouped MoE only for ROCm B>8 and CUDA B>1 (scalar expert path for small B on ROCm and B=1 on CUDA). Add B==1 `RunBatchCore` fast path using scalar `StepLayer` so replay keep=1 matches single-token decode cost. Add env-gated (`NEMOCHONK_PROFILE`) phase timing marks and batch verify/replay/commit timing logs.
- `src/mtp.cpp`: use `kGemvBatch` on ROCm for MTP prefill/commit `GemmBatch` when batch<=8 and weights are prepacked (float quantized input).
- `src/grouped_moe_kernels.cu`: add missing `__syncthreads()` at entry of `scan256` to prevent `plan_kernel` overwriting shared memory while other threads still read the previous scan result (root cause of intermittent CUDA illegal memory access in grouped MoE).
- `tools/t10_kernel_test.cpp`: add `gemv_batch` and `expert` kernel tests.
- `tools/mtp_kernel_bench.{cpp,sh}`: isolated synthetic real-shape dense/MoE microbenchmark (cold-ish 256 MiB weight rotation), modes `all|dense|moe|moe_scalar`.

## Isolated microbenchmark results (B=4, final logs)
HIP (ROCm, `gemv_batch_opt` vs quant+cast+rocblas GEMM, ROCm is target MTP device):
- output 262144x3072: 36.625 ms -> 7.109 ms (5.2x)
- gdp_wq 3072x3072: 0.326 -> 0.100 ms; gdp_wk 9216x3072: 1.103 -> 0.282 ms; gdp_wv 4608x3072: 0.478 -> 0.158 ms; gdp_wo 3072x1536: 0.181 -> 0.049 ms; gdp_w_beta 72x3072: 0.122 -> 0.008 ms
- sparse_wq 4096x3072: 0.409 -> 0.130 ms; sparse_wo 3072x4096: 0.496 -> 0.186 ms; index_wq_b 512x3072: 0.125 -> 0.022 ms
- dense_w1 12288x3072: 1.630 -> 0.337 ms; dense_w2 3072x12288: 1.416 -> 0.483 ms
- moe_gate 512x3072: 0.125 -> 0.022 ms; moe_down 768x3072: 0.163 -> 0.033 ms; moe_up 3072x768: 0.097 -> 0.024 ms
- shared_w1 4096x3072: 0.388 -> 0.126 ms; shared_w2 3072x4096: 0.490 -> 0.178 ms
- MoE grouped vs scalar (28 MoE layers per forward): B=1 1.101 vs 0.264 ms; B=2 2.379 vs 0.633; B=3 3.166 vs 0.968; B=4 4.216 vs 1.317 ms. Since scalar per-layer cost is ~1.3 ms at B=4 and ~0.26 ms at B=1, switching small-B ROCm from grouped to scalar saves ~80 ms on B=4 verify and ~23 ms/token on off-decode B=1.

CUDA (cublas wins dense, so dense GEMM kept; grouped MoE used for B>1):
- output: GEMM 2.584 ms vs kGemvBatch 4.523 ms; most other dense shapes GEMM 1.5-3x faster than kGemvBatch.
- MoE grouped vs scalar: B=1 0.438 vs 0.366; B=2 0.547 vs 0.733; B=3 0.679 vs 1.095; B=4 0.881 vs 1.462 ms.
- Repeated synthetic CUDA grouped-MoE runs after `scan256` barrier fix: 3/3 PASS (previously ~3/5 failed with illegal memory access).

## Validation (run after all changes, on rocbox GPU host)
- `c++ ... -fsyntax-only src/forward.cpp src/mtp.cpp src/runner.cpp` -> PASS.
- `sh tools/build-gpu-kernels.sh both` -> PASS (`build-kernels.log`).
- CPU `tools/mtp_batch_test.cpp` -> `MTP BATCH TEST PASS` (all cases).
- `tools/t10_kernel_test.sh hip|cuda` then run both -> `ALL T10 KERNEL TESTS PASS` (`t10-hip-run.log`, `t10-cuda-run.log`).
- `tools/prefill_kernel_test.sh hip|cuda` then run both -> `ALL PREFILL KERNEL TESTS PASS`.
- `tools/grouped_moe_microbench.cpp correctness` HIP and CUDA -> all realshape cases PASS (max rel_l2 < 1e-7).
- `tools/mtp_kernel_bench` hip/cuda repeated moe runs -> 5/5 PASS; full dense/moe runs PASS (`mtp-batch-opt-hip-final.log`, `mtp-batch-opt-cuda-final.log`).

## Expected impact and risks
- Projected ROCm verify (B=4) drops from ~211 ms baseline toward ~80-100 ms from dense batch GEMV and scalar MoE savings; replay keep=3 uses B=3 path without output projection; replay keep=1 now uses scalar decode path. Off-decode also improves due to scalar B=1 MoE on ROCm, so full-model MTP-vs-off comparison still needs measurement.
- Full model was NOT loaded (per instruction; 63 GB). Must validate on full model: greedy output equivalence vs baseline/off decode across prefill + MTP decode, EOS handling, rejection/replay/rollback at multiple offsets, and measured steady-state ms/token for MTP vs off decode under canonical workload/options.
- Numerical note: ROCm dense small-batch now uses float quantized activations in kGemvBatch (like single-token Gemv) instead of BF16-cast GEMM; differences are within BF16 rounding scale, but full-model logits/argmax should be checked.
- CUDA grouped MoE barrier fix is minimal and repeat tests passed, but full-model CUDA grouped path still needs validation if CUDA is exercised with batch>1.
- `NEMOCHONK_PROFILE` instrumentation is env-gated and disabled by default; it adds a few getenv checks per step and profile marks only when enabled.
