# ROCm transposed dense GEMM/GEMV and fused activation quant+cast

Worktree: `/app/gufo/worktrees/ext-dense`, branch `perf/ext-dense`, base `44ceb45`.
All GPU work was short isolated runs on rocbox; no full-model benchmark and no
`run_nemochonk_perf.py` execution. Microbench sources are in this directory and raw
outputs are `final-bench-*.log`; test outputs are `final-*.log`.

## Selected path
- ROCm dense BF16 weights are stored transposed `[K,N]` in the same resident bytes
  (eligibility: 2-D BF16 `.weight`, excluding `tok_embeddings.weight`, vision,
  `conv1d`; matching F32 `qscale_weight` is transposed as `[K/32,N]`).
- `kGemmTn` calls `rocblas_gemm_ex(op=N, op=N, lda=N)` and was bit-identical
  (`max_abs=0`) to the previous `op=T` call for all tested shapes.
- `kGemvTn` uses a split-K column-parallel kernel (scalar one-thread/column for
  small N, vectorized 8-column/thread for N>=16384 multiple of 8), deterministic
  reduction, and a small workspace sized by `GemvTransposedSplits`.
- CUDA keeps row-major weights (`nc_dense_transposed_weights()` returns 0): CUDA
  cublas `opN` was noisy/slower at small B in `final-bench-cuda-layout.log`.
- `kQuantCastBf16` fuses the existing per-32 MXFP8 activation rounding and BF16
  cast; it was bit-identical to `kQuantRound` + `kCastBf16` in the kernel test.
- `MtpModel`/`MtpSession` share the same resident layout and use the transposed
  ops for MTP dense GEMV/GemmBatch and the shared lm-head when prepacked; the
  standalone row-major MTP test path remains intact.

## ROCm GEMM timings (rocBLAS B=1024, ms; from final-bench-gemm.log)
| N x K | row-major opT | transposed opN | speedup |
|---|---:|---:|---:|
| 3072x3072 | 6.2338 | 5.0443 | 1.236x |
| 9216x3072 | 17.5960 | 14.7302 | 1.195x |
| 4608x3072 | 8.7446 | 7.4776 | 1.169x |
| 1536x3072 | 3.1540 | 2.4015 | 1.313x |
| 3072x1536 | 2.9669 | 2.3083 | 1.285x |
| 72x3072 | 0.2197 | 0.1839 | 1.194x |
| 24x3072 | 0.3475 | 0.2319 | 1.498x |
| 4x3072 | 0.3435 | 0.2185 | 1.572x |
| 256x3072 | 0.3798 | 0.3694 | 1.028x |
| 4096x3072 | 8.8000 | 7.0595 | 1.247x |
| 3072x4096 | 8.2495 | 6.9518 | 1.187x |
| 512x3072 | 0.8620 | 0.8312 | 1.037x |
| 128x3072 | 0.2241 | 0.1866 | 1.201x |
| 768x3072 | 1.4350 | 1.2206 | 1.176x |
| 3072x768 | 1.4434 | 1.3136 | 1.099x |
| 12288x3072 | 23.2194 | 19.3184 | 1.202x |
| 3072x12288 | 27.7840 | 22.9067 | 1.213x |
| 3072x6144 | 13.1952 | 10.2515 | 1.287x |

B=4 timings are also in `final-bench-gemm.log` (ratios 1.03x-1.96x). All
`max_abs_N=0`.

## ROCm GEMV cold-cache timings (ms; 64MB flush per repeat, from final-bench-gemv.log)
| N x K | row-major | transposed split/vec | ratio old/new |
|---|---:|---:|---:|
| 3072x3072 | 0.2145 | 0.2008 | 0.936 |
| 9216x3072 | 0.4463 | 0.5101 | 1.143 |
| 4608x3072 | 0.3010 | 0.3035 | 1.008 |
| 1536x3072 | 0.1206 | 0.1062 | 0.881 |
| 3072x4096 | 0.3817 | 0.2609 | 0.684 |
| 3072x12288 | 0.7646 | 0.5455 | 0.713 |
| 3072x6144 | 0.5400 | 0.3705 | 0.686 |
| 4096x3072 | 0.2730 | 0.2483 | 0.910 |
| 262144x3072 | 6.9961 | vec warm 6.8944 | ~0.99 |

Decode is predicted neutral to slightly faster. Output lm_head uses the
non-split vector kernel; its warm timing is 6.8944 ms vs 6.9544 ms row-major
(and the scalar cold entry includes an extra partial-buffer copy).

## Fused quant+cast (ms, B=1024; final-bench-cast.log)
- K=3072: cast 0.0516 + quant 0.1078 = 0.1594 vs fused 0.0899 (1.77x).
- K=12288: cast 0.3659 + quant 0.5293 = 0.8953 vs fused 0.5019 (1.78x).
- K=768: 0.0762 vs fused 0.0219 (3.48x).

## Validation (all pass)
- `tools/prefill_kernel_test.sh hip` and `cuda`: existing Gemm/Gemv plus new
  `gemm_tn` (max_abs <= 3.8e-6), `gemv_tn` split/vector cases (max_abs <= 3.4e-6),
  and exact fused `quant_cast`; `ALL PREFILL KERNEL TESTS PASS` on both.
- `tools/dense_bench.sh hip` and `cuda`: all 16 cases pass; `DENSE BENCH PASS`.
- `tools/t10_kernel_test.sh hip` and `cuda`: `ALL T10 KERNEL TESTS PASS`.
- `tools/reference_test.cpp`, `tools/mtp_batch_test.cpp`: pass.
- `tools/mtp_test.cpp` legacy row-major MTP run: pass.
- `research/dense-blas/mtp_transposed_check.cpp` with transposed residency,
  transposed `output.weight`/lm table, prepacked MTP scales, and transposed
  MTP dense paths: pass. Same draft tokens (95,23,23), same hidden values, and
  logits differ only at printed 1e-5 rounding (`-2.47564` vs `-2.47565`).
- `forward.cpp`/`mtp.cpp` compile via real build and `build-forward-probe.sh`.

## Memory
Resident bytes are unchanged (same buffers, just permuted host-side before
upload). Loading needs a temporary host transpose buffer up to the largest dense
matrix (<=75 MiB for 3072x12288 BF16) and 32 MiB staging. Forward scratch adds
`gemv_ws` <=192 KiB on ROCm per device scratch (gated to 4 bytes on CUDA);
MTP session adds <=192 KiB per device workspace when transposed path is active.
