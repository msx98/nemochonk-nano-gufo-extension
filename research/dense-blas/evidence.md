# Dense BLAS + prepacked MXFP8 BF16 evidence (worktree nemochonk-a, branch perf/dense-blas)

All GPU runs below were executed sequentially in one clean slot on rocbox after T2 finished (no concurrent compute jobs). No full checkpoint was loaded.

## Build commands (rocbox, from worktree root)
```sh
sh tools/build-gpu-kernels.sh hip
sh tools/build-gpu-kernels.sh cuda
sh tools/prefill_kernel_test.sh hip
sh tools/prefill_kernel_test.sh cuda
sh tools/dense_bench.sh hip
sh tools/dense_bench.sh cuda
```
Build outputs: `build/libnemochonk_hip.so` (links `librocblas.so.5`), `build/libnemochonk_cuda.so` (links `libcublas.so.13`, `libcublasLt.so.13`), `build/prefill-kernel-test{,-cuda}`, `build/dense-bench-{hip,cuda}`. `forward.cpp` syntax check passed: `c++ -std=c++20 -fsyntax-only -D__HIP_PLATFORM_AMD__ -I/app/gufo/volumes/gufo-latest/build/release/sdk/include -Isrc src/forward.cpp` (rc=0).

## API contract
- `Op::kPrepackMxfp8`: p[0]=BF16 weight matrix in/out (in-place), p[1]=FP32 scales [rows, cols/32], n[0]=rows, n[1]=cols (cols%32==0). Replaces each BF16 weight with the exact BF16 encoding of `s == 0 ? 0 : e4m3(pack_e4m3(bf16(w)/s))*s`. e4m3 times a power-of-two scale has at most 4 significant bits and is exactly representable in BF16, preserving scalar MXFP8 semantics with no extra memory.
- `Op::kCastBf16`: p[0]=FP32 src, p[1]=BF16 dst, n[0]=count (RNE). MXFP8-quantized activations (`kQuantRound` output) are exact in BF16.
- `Op::kGemm`: p[0]=prepacked BF16 W [N,K] row-major, p[1]=BF16 X [B,K], p[2]=FP32 Y [B,N], p[3]=nullptr, n={N,K,B}. CUDA: `cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, N, B, K, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`. ROCm: `rocblas_gemm_ex(transpose, none, N, B, K, bf16_r, bf16_r, f32_r, f32_r compute)`.
- `Op::kGemv`: p[0]=prepacked BF16 W [N,K], p[1]=FP32 X [K], p[2]=FP32 Y [N], p[3]=nullptr, n={N,K}. Vectorized warp-per-row (4 warps/block, 16-byte `uint4` BF16 loads, FP32 FMA, width-32 shuffle reduce). Non-null p[3] keeps legacy scalar+scale behavior for unmodified `src/mtp.cpp`.
- `Op::kGemmScalar`, `Op::kGemvScalar`: scalar reference paths identical to previous kernels (raw BF16 + optional FP32 scales; per-element e4m3/ldexp).
- `nc_dense_backend()` returns `rocm:rocblas:bf16` or `cuda:cublas:bf16`; `src/forward.cpp` logs the selected backend at model open.
- `src/forward.cpp` prepacks all resident non-MTP BF16 2D `.weight` matrices with matching `.qscale_weight` once after weight upload (skips `tok_embeddings.weight` and `mtp_*`), syncs, and hot-path Gemm/Gemv pass no scale pointer. Only per-forward activation MXFP8 `Quant` remains; weight e4m3/pack/ldexp round-trips are removed from the hot path. `xbf16` scratch was added for the GEMM input cast.

## Prefill kernel test (`tools/prefill_kernel_test.cpp`, logs in this dir)
Both backends `ALL PREFILL KERNEL TESTS PASS`; zero/argmax all pass, scales=1 max_abs:
- HIP: 16x256x7 max_abs=0; 8x4096x64 max_abs=7.63e-06; 4x12288x8 max_abs=1.53e-05.
- CUDA: 16x256x7 max_abs=0; 8x4096x64 max_abs=7.63e-06; 4x12288x8 max_abs=1.53e-05.
- scales=0 BF16 activation rounding case: 16x256x7 max_abs=0.01937 (max_rel=0.181, tol=0.4607 relative to max_ref), argmax_ok=1 both backends.

## Dense microbenchmark (`tools/dense_bench.cpp`; logs `dense-hip.log`, `dense-cuda.log`)
Each shape uses random BF16 weights [-1,1], power-of-two scales {2^-2..2^1? pattern -2..2}, MXFP8-quantized activations; weights prepacked once, correctness vs `kGemmScalar`/`kGemvScalar` on raw BF16+scales. All rows `pass=yes argmax_ok=yes`, max_abs <= 1.53e-4 on both devices (max_rel values up to ~0.08 occur only on near-zero outputs; absolute error stays <=1.5e-4). Timings are GPU-event ms per call, excluding one-time prepack and activation quant/cast; B=1 is `kGemv` (warp GEMV), B>=16 is BLAS `kGemm`; scalar_ms is legacy scalar kernel.

Selected measured timings (ms) / speedup scalar/new:
| Device | N x K | B | new_ms | scalar_ms | speedup | new GFLOPS |
|---|---|---:|---:|---:|---:|---:|
| ROCm rocblas | 1024x1024 | 1 | 0.01940 | 0.1120 | 5.77x | 108 |
| ROCm rocblas | 1024x1024 | 256 | 0.1282 | 1.319 | 10.29x | 4189 |
| ROCm rocblas | 4096x4096 | 1 | 0.04357 | 0.4733 | 10.86x | 770 |
| ROCm rocblas | 4096x4096 | 256 | 2.552 | 49.71 | 19.48x | 3366 |
| ROCm rocblas | 12288x4096 | 16 | 2.711 | 8.521 | 3.14x | 594 |
| ROCm rocblas | 12288x4096 | 256 | 7.730 | 148.98 | 19.27x | 3334 |
| ROCm rocblas | 4096x12288 | 256 | 8.312 | 483.06 | 58.11x | 3100 |
| CUDA cublas | 1024x1024 | 1 | 0.003971 | 0.01331 | 3.35x | 528 |
| CUDA cublas | 1024x1024 | 256 | 0.008704 | 0.5885 | 67.61x | 61681 |
| CUDA cublas | 4096x4096 | 16 | 0.02130 | 0.4359 | 20.46x | 25206 |
| CUDA cublas | 4096x4096 | 256 | 0.05755 | 5.628 | 97.79x | 149263 |
| CUDA cublas | 12288x4096 | 256 | 0.2256 | 16.53 | 73.29x | 114249 |
| CUDA cublas | 4096x12288 | 256 | 0.2130 | 18.64 | 87.54x | 120999 |

Full per-case max_abs/max_rel/timings are in `dense-hip.log` and `dense-cuda.log`.

## Integration / remaining validation
Main build + full-model equivalence/throughput still need the manager's normal main build and 8897 run (this worker was forbidden to load the checkpoint). `src/mtp.cpp` is untouched; its `mtp_*` Gemv calls pass a non-null scale pointer and therefore take the compatibility scalar path. Shared `output.weight` is prepacked, so MTP's lm_head call with nullptr scales uses the same quantized weights as the target; validate MTP draft parity in the next full-model run.
