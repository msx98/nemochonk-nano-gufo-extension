# Grouped MXFP4 MoE prefill (T2, worktree `nemochonk-b`, branch `perf/grouped-moe`)

## Files (new dedicated files only; no existing files edited, nothing committed)
- `src/grouped_moe.hpp` — shared ABI, `GroupedMoeCall`, `ComputeGroupedMoeLayout` workspace layout.
- `src/grouped_moe_kernels.cu` — device routing/plan/gather/grouped Up/Down/reduce for CUDA sm_89 and HIP gfx1151.
- `tools/grouped_moe_microbench.cpp` — standalone synthetic/real-shape correctness oracle + microbenchmark.
- `research/grouped-moe/logs/*.log` — raw run outputs from rocbox.

## Integration API contract (`src/grouped_moe.hpp`)
Exports from `libnemochonk_grouped_cuda.so` / `libnemochonk_grouped_hip.so`:
- `std::size_t nc_grouped_moe_workspace_bytes(int B, int topk, int E, int latent, int expert_dim)`
- `int nc_grouped_moe(int ordinal, const GroupedMoeCall* call)` — async on current stream, returns runtime status; no host sync and no GPU->CPU readback anywhere inside.
- `const char* nc_grouped_moe_error(int status)`

Caller allocates one workspace sized by `ComputeGroupedMoeLayout` (256-byte aligned sub-buffers: counts/cursor/offsets, sorted_slot/slot_to_pos, tile descriptors, gathered `[N,latent]`, hidden `[N,expert_dim]`, expert_out `[N,latent]`, N=B*topk; `total_bytes` at B=256/topk=10/latent=768/expert_dim=4096 is ~58 MiB, at B=64 ~15 MiB). `GroupedMoeCall` fields: `experts` device `ExpertPtrs[E]` (existing table in `forward.cpp`), `route_ids`/`route_weights` device `[B,topk]` from existing `kRoute`, `latent_in` device float `[B,latent]`, `latent_out` device float `[B,latent]`, `workspace`, dims, `relu_clamp`, `mxfp8_rounding`.
- Caller applies the existing input MXFP8 rounding to `latent_in` when `ForwardOptions::mxfp8_rounding` is on (matches existing `MoeBatch`), then passes the quantized buffer; `mxfp8_rounding` in the call enables ReLU^2 activation MXFP8 quantization (per-32 block e4m3 + pow2 scale) after Up. The kernel does not norm/up-project `routed_expert_norm` / `routed_expert_up_proj` / shared expert; manager dispatch keeps those existing calls.
- Requires `latent % 32 == 0`, `expert_dim % 32 == 0` (real model 768/4096). Handles any positive B (tested 1..256), duplicate or empty expert assignments, arbitrary per-expert counts. Scatter ordering is atomic; final weighted reduce sums k=0..topk-1 in fixed order (deterministic order, no atomics).
- Manager dispatch sketch for `forward.cpp MoeBatch`:
```
auto call = nemochonk::gpu::GroupedMoeCall{ l.experts.ptr(), s.route_ids.ptr(),
    s.route_weights.ptr(), latent, s.latent.ptr(), s.grouped_moe_workspace.ptr(),
    B, c.active_experts, c.experts, c.latent, c.expert_dim,
    float(c.relu_clamp), options.mxfp8_rounding ? 1 : 0 };
Check(nc_grouped_moe(DeviceIndex(d), &call));
```
Load the grouped kernel library with `gufo::platform::Library` on the same ordinal as dense kernels; allocate workspace in `Scratch` using `ComputeGroupedMoeLayout(...).total_bytes`.

## Device pipeline (single host call, no per-token or per-expert host loop/sync)
1. `reset_kernel` zero `counts[E]`/`cursor[E]`.
2. `histogram_kernel`: one thread per assignment `route_ids[i]`, atomicAdd into expert counts.
3. `plan_kernel`: one 256-thread block scans counts into exclusive `offsets[E+1]`/`cursor`, scans `ceil(count/16)` into tile offsets, writes device descriptors `(expert, start, count)` into fixed-capacity `E + ceil(N/16)` arrays and device `total_tiles`.
4. `scatter_kernel`: atomicAdd per-expert cursor to write `sorted_slot[pos]` and inverse `slot_to_pos[slot]`.
5. `gather_kernel`: contiguous float4 gather of token latents into expert-sorted `[N,latent]`.
6. `grouped_gemm_kernel<true>` Up (768 -> 4096, packed `w1` `[4096,384]`, scale `[4096,24]`): grouped MXFP4 GEMM, 16x64 output tiles, fused E2M1 nibble + E8M0 scale unpack, ReLU^2 tanh clamp, optional per-32 MXFP8 quant epilogue. CUDA sm_89 uses two variants: WMMA `m16n16k16` BF16 fragments, 4 warps, FP32 accumulation, KBlock=64 shared BF16 tiles. HIP gfx1151 uses `rocwmma` BF16 `fragment<matrix_a/b,16,16,16,bfloat16_t>` (4 waves/warp32, 16x16 per wave), same shared BF16 staging and epilogue; SIMT fallback kernel remains in source but launcher dispatches rocWMMA.
7. `grouped_gemm_kernel<false>` Down (4096 -> 768, `w2` `[768,2048]`, scales `[768,128]`): same grouped kernel, no activation/quant.
8. `reduce_kernel`: per token float4 weighted scatter-reduce over k=0..topk-1 using `slot_to_pos`.

Grid for both GEMMs is `(ceil(out_cols/64), max_tiles)`; inactive descriptor slots return after reading device `total_tiles`.

## Build commands (rocbox; worked)
```
cd /app/gufo/worktrees/nemochonk-b
/opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx1151 -fPIC -shared -x hip src/grouped_moe_kernels.cu -o build/libnemochonk_grouped_hip.so
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared src/grouped_moe_kernels.cu -o build/libnemochonk_grouped_cuda.so
c++ -std=c++20 -O3 -DGROUPED_HIP -D__HIP_PLATFORM_AMD__ -Isrc -I/opt/rocm/include tools/grouped_moe_microbench.cpp -Lbuild -Wl,-rpath,$PWD/build -lnemochonk_grouped_hip -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -o build/grouped-moe-bench-hip
c++ -std=c++20 -O3 -Isrc -I/usr/local/cuda/include tools/grouped_moe_microbench.cpp -Lbuild -Wl,-rpath,$PWD/build -lnemochonk_grouped_cuda -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o build/grouped-moe-bench-cuda
```

## Run commands and results (exclusive GPU slot approved by manager; no full model loaded)
```
ssh rocbox 'cd /app/gufo/worktrees/nemochonk-b && ./build/grouped-moe-bench-cuda correctness && ./build/grouped-moe-bench-cuda bench'
ssh rocbox 'cd /app/gufo/worktrees/nemochonk-b && ./build/grouped-moe-bench-hip correctness && ./build/grouped-moe-bench-hip bench'
```

### Correctness (host scalar oracle; tolerance passed: rel L2 <= 0.02 and max_abs <= 0.02*max(1, ref_max); no bitwise forcing)
CUDA sm_89 (RTX 4070 Ti Super), `logs/cuda-correctness.log`:
- PASS small B=1 E=16 L=64 D=128 uniform mxfp8=1: rel_l2=1.60e-8, max_abs=3.05e-5
- PASS small B=1 E=16 empty mxfp8=1: rel_l2=0, max_abs=0
- PASS small B=16 E=32 L=128 D=256 uniform mxfp8=1: rel_l2=2.14e-8
- PASS small B=16 skewed mxfp8=0: rel_l2=2.96e-3 (BF16 activation rounding), max_abs=9.08
- PASS small B=64 E=512 L=128 D=256 uniform mxfp8=1: rel_l2=2.54e-8
- PASS small B=64 E=512 empty mxfp8=1: rel_l2=2.71e-8
- PASS small B=256 E=512 uniform/skewed mxfp8=1: rel_l2=2.54e-8 / 2.22e-8
- PASS small B=256 single mxfp8=0: rel_l2=3.03e-3
- PASS realshape B=1 E=16 L=768 D=4096 empty mxfp8=1: rel_l2=3.02e-8
- PASS realshape B=16 E=16 uniform mxfp8=1: rel_l2=8.34e-8
- PASS realshape B=64 E=16 skewed mxfp8=1: rel_l2=1.11e-4, max_abs=8.85 (ref_max=11355)
HIP gfx1151 (Radeon 8050S), rocWMMA build, `logs/hip-rocwmma-correctness.log`:
- All 12 cases PASS; mxfp8=1 max observed rel_l2=4.01e-5 (small B=16 L=128/D=256 uniform) and still within tolerance (rel L2 <= 0.02), not <=8.3e-8; realshape B=64 skewed rel_l2=7.94e-8, max_abs=1.95e-3; mxfp8=0 BF16 cases rel_l2=2.96e-3 / 3.03e-3 matching CUDA behavior.
- Earlier SIMT HIP build also passed with rel_l2=0 on mxfp8 cases (`logs/hip-correctness.log`) before rocWMMA switch.

### Real-shape timings (E=512, topk=10, latent=768, expert_dim=4096, mxfp8=1, synthetic MXFP4 weights; median of 5 after 2 warmups; host-sync wall time around one `nc_grouped_moe` call; useful GFLOP/s = 4*N*768*4096 / time)
CUDA sm_89 (`logs/cuda-bench.log`):
| B | N=B*10 | median ms | useful GFLOP/s |
|---|---|---|---|
| 1 | 10 | 0.9536 | 132.0 |
| 16 | 160 | 7.775 | 258.9 |
| 64 | 640 | 20.05 | 401.6 |
| 256 | 2560 | 27.52 | 1170.5 |
HIP gfx1151 rocWMMA (`logs/hip-rocwmma-bench.log`):
| B | N=B*10 | median ms | useful GFLOP/s |
|---|---|---|---|
| 1 | 10 | 1.811 | 69.5 |
| 16 | 160 | 25.30 | 79.6 |
| 64 | 640 | 81.95 | 98.3 |
| 256 | 2560 | 92.73 | 347.4 |
HIP gfx1151 SIMT baseline before rocWMMA (`logs/hip-bench.log`): 2.674 / 32.73 / 87.44 / 118.40 ms (47.1 / 61.5 / 92.1 / 272.1 useful GFLOP/s). rocWMMA improves B=1 by 32% and B=256 by 22%; B=64 latency dominated by 512-expert tile overhead on iGPU.

## Backend selection
- CUDA: sm_89 BF16 WMMA path (`nvcuda::wmma`), requires `-arch=sm_89` (or >= sm_80).
- HIP: gfx1151 rocWMMA BF16 path (`rocwmma::bfloat16_t`, wave32 fragments), compiled with `hipcc --offload-arch=gfx1151` and system rocWMMA headers. Earlier SIMT tiled kernel retained in `src/grouped_moe_kernels.cu` as fallback but not dispatched.

## Limitations / next work
- Tile M is compile-time 16 (`kGroupedMoeTileM`); with 512 experts at B=64 only ~1.25 assignments/expert, so tensor tiles are heavily masked and latency is nearly flat vs B=256 on CUDA (20.05 vs 27.52 ms). Increasing prefill chunk B (e.g., 256) and/or using smaller expert-tile launch granularity / persistent work queue is the next optimization; API accepts B>=256.
- Current kernel launches 8 kernels per `nc_grouped_moe` (not per token/expert), no graph capture yet; host wall timing includes per-launch overhead and final sync.
- CUDA mxfp8=0 differs from scalar FP32 oracle by ~0.3% rel L2 because WMMA inputs are cast to BF16; mxfp8=1 hidden values are exact BF16 representations of e4m3*pow2, so deltas are ~1e-8. Numerical tolerance is documented in microbench; no bitwise claim.
- HIP rocWMMA path uses BF16 staging; performance is below CUDA and iGPU latency at B=16/64 is dominated by tile/weight-dequant work per expert; possible next steps: fuse/widen KBlock, vectorized packed-weight loads, or persistent tile scheduler.
- T9 (manager) integrated grouped MoE into main `forward.cpp`: optional `libnemochonk_grouped_{hip,cuda}.so` load in `Gpu`, `Scratch.grouped_ws` allocation via `ComputeGroupedMoeLayout`, `MoeBatch` grouped dispatch with scalar per-token fallback when libs/workspace absent. See `research/grouped-moe/main-build.md` for build evidence. GPU full-model validation is still pending.

## Audit caveats (T6 independent audit)
- Workspace size in earlier notes is decimal MB, not MiB (B=64/topk=10 ~15 MB; B=256 ~58 MB).
- HIP mxfp8 max observed rel_l2 was 4.01e-5 (still within rel L2 <= 0.02); CUDA mxfp8 values ~1e-8. Microbench oracle shares quantization helper code; not an independent quant implementation.
- Out-of-range route IDs fall back to expert 0 output rather than trapping. GPU logs were audited from saved outputs, not independently rerun by the auditor.
