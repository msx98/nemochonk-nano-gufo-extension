# NemoChonk performance progress

Updated 2026-12-18. Baseline commit **9edd947**; current master includes the integrated optimization commits through **f215861** plus the disk-only cache slot-lifetime fix. Full-model GPU acceptance passed with the canonical `--cache-ram-bytes off --cache-disk-bytes 1073741824` configuration; see the latest validation section below. Earlier sections record historical worker status and blockers.

## Acceptance targets (PERFORMANCE_PLAN.md)

| Metric | Baseline | Initial target | Stretch |
|---|---:|---:|---:|
| Cold-cache PP 64 | 21.5 t/s | no regression | — |
| Cold-cache PP 2048 | 20.04 t/s (at 2201) | >= 100 t/s | >= 200 t/s |
| Decode TG 128+ | 7.16 t/s | >= 10 t/s | >= 15 t/s |
| MTP net TG | 6.47 t/s | demonstrably > MTP off | — |

Full-model GPU qualification and the canonical 1 GiB disk-only cache benchmark are complete; see the latest validation section at the end of this file.

## Historical integration status before direct follow-up

| Work | Implementation | Evidence | Validation status |
|---|---|---|---|
| T1/T8 dense BLAS + MXFP8 prepack/cast + GEMV | rocBLAS/cuBLAS BF16 GEMM with FP32 accumulation, `kPrepackMxfp8`, `kCastBf16`, scalar fallbacks/ref | `research/dense-blas/evidence.md`, `main-build.md`, `main-build-cmake.log` | Kernel microbench/tests ran in worktree A; full-model main integration unvalidated |
| T2/T6/T9 grouped MXFP4 MoE | Device route histogram/scatter, grouped WMMA/rocWMMA Up/Down, optional `libnemochonk_grouped_{hip,cuda}.so`, scalar per-token fallback; T6 audit ACCEPT-WITH-CAVEATS | `research/grouped-moe/evidence.md`, `main-build.md` | Microbench in worktree B/T6 audit persisted; full-model main integration unvalidated |
| T3/T10 chunkwise GDP + sparse MQA batching | Batch kernels `kConvBatch`, `kGdpChunk`, `kGatedRmsBatch`, `kIndexScoreBatch`, `kTopKBatch`, `kAttentionBatch`, batched `cache_write`; `GdpBatch`/`SparseMqaBatch` host loops removed | `research/gdp-sparse/T3_design.md`, `T10_implementation.md`, `main-build.md` | Kernel test and `prefill_forward_check` compiled both HIP/CUDA only; not run |
| T4 batched trunk verification/rollback | `ForwardBatchAllLogits`, `CommitPrefix`, `RollbackBatch`, target GDP/KV/index checkpoint restore, bounded MTP row capture/restore, `Runner::DecodeStep` single batched target pass + greedy verify plan | `research/mtp-batched/evidence.md`, `tools/mtp_batch_test.cpp`, `tools/mtp_batch_model_check.cpp` | CPU transaction/plan tests PASS in main; full-model GPU check (gated `NEMOCHONK_ALLOW_FULL_MODEL=1`) not run |
| T4b batched MTP prompt prefill | Fresh DeepSeek worker `ses_d77b7bd31ffeRgxMXHfLUMvjOq` implementing batch MTP prefill in `src/mtp.{hpp,cpp}` (replacing per-token `mtp->Step` loop in `Prefill`); distilled findings/pseudocode in `research/mtp-batched/t4b_implementation_brief.md` | in progress; report diff/tests when returned | Implementation in progress; compile/CPU checks by worker, GPU validation pending |
| T5/T12 verification matrix + harness | `research/perf/test_matrix.md`, `run_nemochonk_perf.py`, `bench_8897_nemochonk.py`, `route_edge_test.cpp` copied into main | `research/perf/README.md` | py_compile + `--help` PASS; route edge CPU test PASS in main; full PP/decode/MTP sweep UNRUN |

## Local CPU/static checks already run in main

- `tools/mtp_batch_test.cpp`: compiled and ran locally -> `MTP BATCH TEST PASS` (reject/accept offsets, full acceptance, EOS offsets, max_tokens cap, no-MTP equivalence, transaction prefix equivalence).
- `research/perf/run_route_edge_test.sh`: compiled and ran locally -> `ROUTE EDGE TEST PASS` (ties, duplicate score/bias, k and reject validation).
- `python3 -m py_compile research/perf/{run_nemochonk_perf,bench_8897_nemochonk}.py` + `--help`: PASS.
- `c++ -fsyntax-only` on main `src/forward.cpp`, `src/mtp.cpp`, `src/runner.cpp` after T4 merge: rc=0.
- Earlier main CPU-only kernel/Gufo build: `sh tools/build-gpu-kernels.sh both` rc=0 and `cmake --build . --target gufo` rc=0 (pre-T4 merge; log `research/gdp-sparse/main-build-cmake.log`). Main release rebuild is required after T4b lands.
- `t10_kernel_test` HIP/CUDA binaries compiled, not executed; `prefill_forward_check` HIP syntax-only rc=0.

## Historical blockers (resolved for current validation run)

- **No GPU slot.** NVIDIA RTX 4070 Ti SUPER is held by the existing `gufo serve llm` Qwen3.8-Flash-Next server pid 65208 on `127.0.0.1:18203` (~15,770 MiB / 16,376 MiB), which must not be disturbed or restarted.
- AMD gfx1151 iGPU: KFD shows host process PID 2610680 outside this PID namespace; earlier sysfs sampling showed ~54 GiB GPU active. Host memory is near exhausted (`free -g`: 61 GiB total, 59 used, ~3 free/2 available), so even CPU-side heavy builds/loads are constrained. No GPU or full-model load should be launched until a slot is free.
- `PERF_PROGRESS.md` remains unvalidated until the full-model matrix runs; do not commit claimed speedups before measurement.

## Historical next steps (see direct follow-up below for current status)

1. Receive T4b worker concrete diff + compile/CPU test evidence; integrate its `Prefill` call-site hook into `forward.cpp`, check prepacked shared `output.weight`/lm_head compatibility, rebuild main kernels/release CPU-only.
2. Re-review T10/T9/T4 integration for interface interactions (e.g. `Scratch::logits` 8x vocab, batched sparse `score_stride`, T4 replay through batched `StepLayerBatch`, MTP prompt prefill row/cache semantics).
3. When a GPU slot is free (one job at a time): compile/run `t10-kernel-test{,-cuda}`, `prefill-forward-check`, `mtp-test`, `mtp_batch_model_check`, then full-model `run_nemochonk_perf.py --spec both --archive` and 8897 off/on; record actual placement/memory/disk-read telemetry and compare against targets.
4. Commit validated increments in main after parity + throughput evidence; keep fallback paths known-good; report measured hardware bottleneck and next fix if targets remain unreachable.


## Direct integration follow-up — 2026-12-18

- Integrated T4b's prompt and accepted-prefix call sites. Single-layer MTP
  prompt prefill now computes **only** the cache-producing linear/norm/K/V/
  index-K projections: expensive attention scores, query projections, FFN
  and lm head cannot influence subsequent rows and are skipped. Same
  cache-only shortcut applies to pending single rows; full draft path unchanged.
  Production MTP dense matrices are prepacked in the existing resident-weight
  MXFP8 pass; standalone raw-weight callers retain their scalar reference path.
- Fixed an actual top-k correctness defect exposed by T10: threshold ties
  were racing strictly greater scores into the limited selected list.
  Keep all greater scores first and fill ties by ascending position.
- Batch rollback/replay now backs up GDP and sparse overwritten rows on their
  owning device using nc_copy instead of CPU round trips. Replay hidden
  states are retained; Reset/RestoreSnapshot clear a pending transaction.
- Updated CPU tests for MTP prefill bounds/tokens and the isolated real MTP
  test for split-chunk cache-only vs full-step continuation.
- Rebuilt and deployed main `/app/gufo/volumes/gufo-latest/build/release/gufo`
  and all HIP/CUDA kernel libraries. Preserved old binary as
  `gufo.pre-nemochonk-perf`, prior dense libs as `*.so.pre-topk`.
- Corrected router metadata auto-discovery for integrated directory vision
  checkpoints and the benchmark harness's RAM cache off flag/archive context.
  Router capabilities tests and config validation passed.
- **PASS**: T10 kernel checks HIP and CUDA (including tied top-k); prefill
  kernel checks HIP and CUDA; CPU MTP verification/bounds checks; isolated
  CUDA MTP test with real 1791 MiB MTP resident weights and synthetic 128-row
  embedding/head (cache-only continuation relative logits L2 = 0).
  Initial GPU T10 failed the tie case before the fix. Initial isolated MTP
  test had mismatched synthetic embedding/head sizes; reran with equal 128 rows.
- Full-model qualification job was launched after explicit user authorization
  to evict Qwen. Router had immediately reloaded Qwen, so the existing s6
  router service is held down for exclusive validation and the job restores
  it automatically on exit. Current run:
  `/home/ubuntu/benchmarks/runs/nemochonk-perf-20261218-085714`
  (off/mtp, PP64/512/2048/8192, TG128, one sample each). Job stdout on
  rocbox-terminal: `/run/user/1000/mcp-shell/17222/out`.
  Full-model throughput and parity are not yet established; 8897 and
  post-optimization cache/vision regression remain pending.

## Direct optimization round — 2026-12-18 (manager)

Baseline (`nemochonk-perf-20261218-094203`, commit 67f3bca): PP64 59.90, PP512 160.92,
PP2048 163.74, PP8192 148.40 tok/s; decode off 9.64, MTP 8.33 tok/s (89.3% acceptance).
Main repo integration commit: a76b58a (`models.ini` NemoChonk profile, integrated-vision
router metadata + test). Extension commits: 6994edc (evidence/harness/profiling helpers),
44ceb45 (kernel optimizations below).

Implemented and isolated-tested (HIP + CUDA kernel tests PASS):
- Grouped MoE rewrite (src/grouped_moe_kernels.cu): packed tile M64/N128, 256 threads,
  vectorized uint4 packed-weight decode via BF16 base table, adaptive M16 fragments;
  microbench HIP B1024 51.6 ms/layer (CUDA 19.7 ms/layer), correctness all cases PASS.
- GDP chunk recurrence rewritten warp-per-(head,v) with register state and warp reductions;
  single-token kGdp routed to same kernel; t10 tests PASS.
- Sparse MQA: vectorized uint2 K/V loads, 4-warp value accumulation, fast bitwise e4m3
  decode; index_score_batch hoists key decode across heads; t10 attention/index tests PASS.
- Fused read+norm kernel (kReadNorm) and vectorized wide_write.
- Integrated next-low-hanging route_parallel/kRouteScalar/kArgmax device argmax (MTP);
  prefill kernel tests + argmax tests PASS.

Measured in profile harness (context 131072, chunk 1024):
- Prefill off: PP2048 295.6 tok/s (1.81x), PP8192 287.2 tok/s (1.94x).
- Per-chunk ROCm breakdown (chunk0/8192): total ~3.37s; moe_grouped ~0.86-0.93s,
  gdp_gemm ~0.94s, moe_dense ~0.50s, gdp_recur ~0.27s, sparse_proj ~0.11s,
  sparse_attn 0.11s->0.50s with context, sparse_index 0.01->0.09s, moe_route ~0.087s,
  gdp_conv ~0.067s; CUDA chunk ~0.19-0.24s.
- Decode off (prompt 64, disk-cache off, 64 tok): 17.8 tok/s (~53.6 ms/token).
- MTP (64 tok): 12.36 tok/s, drafts 53/accepted 46; accept round ~230ms
  (verify ~213ms, draft ~16ms), rejection round ~425-449ms (replay ~194-217ms).
  MTP verification/replay is now the critical path; full-matrix parity/benchmark pending.

Delegated in parallel (worktrees under /app/gufo/worktrees, branches perf/ext-*):
- ext-mtp: profile/optimize ForwardBatchAllLogits B=4, rollback/replay, MTP speedup.
- ext-sparse: long-context sparse attention/index/topk kernels.
- ext-dense: dense GEMM path (transposed layout/Gemv compatibility, hipBLASLt, activation reuse).
- ext-gdp: GDP/conv/norm and further grouped-MoE kernel tuning.

## Final integrated benchmark and disk-only cache fix — 2026-12-18

Production configuration check (`context=131072`, `--cache-ram-bytes off
--cache-disk-bytes 1073741824`, `NEMOCHONK_PREFILL_BATCH=1024`):

- Previous failure `a RAM cache budget of 536870912 bytes is too small for its
  backing` came from NemoChonk not opting into main Gufo's bounded-staging
  `cache::Capabilities::inline_disk_capture`. Enabled `inline_disk_capture` in
  `EmptyAdapter::GetCapabilities()` and freed the temporary full-snapshot
  `capture_cache_` after capture/restore.
- Fixed repeated `capture_failed reason=invalid cache v2 manifest` on generated
  frontier captures: async frontier capture acquired a cache slot after the
  request lease destroyed its `ForwardSession`, so the adapter reported zero
  valid rows against a nonempty snapshot. Moved the `ForwardSession` and saved
  logits into the persistent cache slot (`EmptySlot`) so checkpoint state
  survives across request leases; `EmptyAdapter::Invalidate` resets idle slots.
- Full-model run `nemochonk-perf-20261218-123655`
  (`research/perf/profile-integrated-final-disk1g.log`):
  - off: PP64 112.21, PP512 270.36, PP2048 391.36, PP8192 398.78 tok/s;
    decode 18.66 tok/s (128 generated). Disk cache check passed:
    `reuse=disk`, `cached_tokens=2052`, `published_bytes=724762648`,
    `output_match=true`.
  - mtp: PP64 119.65, PP512 365.65, PP2048 362.08, PP8192 392.66 tok/s;
    decode 22.72 tok/s (128 generated, drafts 106/accepted 92, output parity).
    Disk cache check passed: `reuse=disk`, `cached_tokens=2052`,
    `published_bytes=811294808`, `output_match=true`.
  - Residency: ROCm off 42,306 MiB / MTP 44,097 MiB; CUDA 13,070 MiB both.
  - Early-slot probe published both prompt (`tokens=64`) and generated-frontier
    (`tokens=68`) checkpoints; restored checkpoint and captured frontier again
    with no validation failures (`research/perf/slot-test-server.log` was
    removed after verification; evidence summarized here).
  - All acceptance targets passed: PP2048 >= 200 tok/s, TG >= 15 tok/s,
    MTP net decode > MTP off, and both disk-cache checks `ok=true`.
