# T8: T1 dense BLAS integrated into main checkout — release build evidence (2026-12-18)

Scope: integration + build only. No full-model test, server, or GPU benchmark run (manager GPU slot pending).

## Files integrated into /app/gufo/extensions/nemochonk (master @ 67f3bca, uncommitted)
Patch from worktree nemochonk-a applied with `git apply` (clean, base identical):
```sh
git -C /app/gufo/worktrees/nemochonk-a diff -- src/device_kernels.hpp src/device_kernels.cu src/forward.cpp tools/build-gpu-kernels.sh tools/prefill_kernel_test.cpp > /app/gufo/worktrees/t1-src.patch
git -C /app/gufo/extensions/nemochonk apply /app/gufo/worktrees/t1-src.patch   # rc=0
cp tools/dense_bench.cpp tools/dense_bench.sh <ext>/tools/
cp research/dense-blas/* <ext>/research/dense-blas/   # evidence.md + dense-{hip,cuda}.log + prefill-{hip,cuda}.log
```
All 7 source/tool files byte-identical to worktree A (`cmp -s` IDENTICAL). Pre-existing untracked research dirs (disk-cache, mtp-integration, vision-e2e) untouched; worktrees b/d/e untouched. `git status`: M src/device_kernels.{hpp,cu}, M src/forward.cpp, M tools/build-gpu-kernels.sh, M tools/prefill_kernel_test.cpp, ?? tools/dense_bench.{cpp,sh}.

## Kernel libs rebuild (rocbox, CPU-only compile)
```sh
ssh rocbox 'cd /app/gufo/extensions/nemochonk && sh tools/build-gpu-kernels.sh hip && sh tools/build-gpu-kernels.sh cuda'  # rc=0
```
Loaded path verified: runner.cpp defaults kernel_directory to `<ext>/build` (or $NEMOCHONK_KERNEL_DIR); forward.cpp/mtp.cpp dlopen `<kernel_directory>/libnemochonk_{hip,cuda}.so`. Production log confirms `kernel_directory=/app/gufo/extensions/nemochonk/build`. `find` in build/release found no other libnemochonk copies — no extra copy needed.
- build/libnemochonk_hip.so 972088→980192 B, 04:40→06:44 (links librocblas.so.5)
- build/libnemochonk_cuda.so 1586464→1619896 B, 04:40→06:44 (links libcublas.so.13, libcublasLt.so.13)
- vision libs rebuilt same run (unchanged sources)
Symbol checks: hip lib has `nc_dense_backend`, `rocm:rocblas:bf16`, undefined `rocblas_gemm_ex`; cuda lib has `cuda:cublas:bf16`, undefined `cublasGemmEx`.

## Main release binary (rocbox)
```sh
ssh rocbox 'cd /app/gufo/volumes/gufo-latest/build/release && cmake --build . --target gufo'  # rc=0
```
Full log: research/dense-blas/main-build-cmake.log. CMake options preserved (no reconfigure; cache has GUFO_EXTENSION_DIRS=/app/gufo/extensions/nemochonk, CMAKE_BUILD_TYPE=Release, ninja). Key steps: `[4/6] Building CXX ... gufo_nemochonk_gpu.dir/app/gufo/extensions/nemochonk/src/forward.cpp.o` (extension source path confirmed), `[5/6] Linking HIP static library libgufo_nemochonk_gpu.a`, `[6/6] Linking HIP executable gufo`.
- build/release/gufo 109755080→109757640 B, 05:56→06:55
- forward.cpp.o + mtp.cpp.o rebuilt 06:55; `nc_dense_backend` present in forward.cpp.o; `NemoChonk forward:` log strings in gufo binary.

## Proposed full-model validation (next turn, after manager grants GPU slot)
1. Start server with new binary (kernel dir default): `/app/gufo/volumes/gufo-latest/build/release/gufo serve ... --port 8897`; require startup log line `NemoChonk forward: dense backend ROCm=rocm:rocblas:bf16 CUDA=...` and prepack sync completion.
2. Text parity vs prior baseline responses (research/disk-cache, research/vision-e2e saved responses): greedy token + logprob agreement; watch for `nc_error` BLAS failures.
3. MTP path: mtp_* weights intentionally not prepacked (scalar compat path via non-null scale pointer); `output.weight` shared/prepacked — verify draft acceptance-rate parity vs baseline.
4. Throughput: compare prefill/decode tok/s vs recorded baselines (T1 microbench predicted 3–58x dense GEMM, 3.4–10.9x GEMV; full-model delta expected smaller, GEMM-bound layers only).
5. Sanity: `/proc/<pid>/maps` shows libnemochonk_hip.so loaded from extensions/nemochonk/build (same check as research/vision-e2e/run-fresh.sh).
