# T10: chunkwise GDP + sparse MQA batching integrated into main checkout (2026-12-18)

Scope: ported T10 changes from worktree `nemochonk-c` onto main's working tree (which already carries T8/T1 dense BLAS/prepack and T9/T2 grouped MoE). No GPU execution or commit (both GPUs occupied by existing processes; see `PERF_PROGRESS.md`).

## Integration details
- `src/device_kernels.hpp`: appended `kConvBatch`, `kGdpChunk`, `kGatedRmsBatch`, `kIndexScoreBatch`, `kTopKBatch`, `kAttentionBatch` after T1's `kGemvScalar`.
- `src/device_kernels.cu`: added the six batched kernels plus `warp_sum`; extended `cache_write` with batch dims (`n[4]=B`, `n[5]=base_pos`); wired dispatch cases. T1 dense BLAS kernels and dispatch untouched.
- `src/forward.cpp`: added `scores_batch`, `selected_ids`, `score_stride` to `Scratch` (sparse only, included in `Bytes()`); `GdpBatch` and `SparseMqaBatch` now dispatch batched kernels (no per-token host loops); T1 dense GEMM/GEMV calls and T9 grouped MoE dispatch retained. Decode paths (`Gdp`, `SparseMqa`) unchanged.
- `tools/prefill_forward_check.cpp`: tolerance + argmax verification, 70-token chunk boundary 64, 64+1+5 small-batch split; `tools/build-gpu-kernels.sh` unchanged from T8/T9 grouped additions; added `tools/t10_kernel_test.cpp` and `tools/t10_kernel_test.sh`.

## Build commands (rocbox, CPU-only)
```sh
ssh rocbox 'cd /app/gufo/extensions/nemochonk && sh tools/build-gpu-kernels.sh both && sh tools/t10_kernel_test.sh hip && sh tools/t10_kernel_test.sh cuda'
ssh rocbox 'cd /app/gufo/volumes/gufo-latest/build/release && cmake --build . --target gufo'
```
All rc=0. Logs: `research/gdp-sparse/main-build-cmake.log`.
- `build/libnemochonk_hip.so` 1,008,368 B; `build/libnemochonk_cuda.so` 1,720,848 B
- `build/t10-kernel-test` 68,280 B; `build/t10-kernel-test-cuda` 68,328 B (compiled only, not run)
- `build/release/gufo` 109,762,008 B, rebuilt forward.cpp.o + mtp.cpp.o

## Pending GPU validation plan
1. Run `build/t10-kernel-test` and `build/t10-kernel-test-cuda` on free slots; require `ALL T10 KERNEL TESTS PASS` (all batch vs single/kernel-reference deltas within printed tolerance; top-k order/multiset checks).
2. Build/run `tools/prefill_forward_check.sh` (or compile binary via its build script) with new main libs; require `PREFILL FORWARD CHECK PASS` for token vs chunk/split/boundary/64+1+5 logits tolerance and argmax.
3. Add/run >2048-context full-model check (or rely on kernel test plus long prompt) to exercise `kTopKBatch` + `kAttentionBatch` selected-ids path end-to-end, then dialog parity vs saved baselines, throughput vs baseline, MTP parity, and 8897 dashboard capture; commit validated increment after all pass.
