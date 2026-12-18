# T9: T2 grouped MoE integrated into main checkout — CPU-only build evidence (2026-12-18)

Scope: copied `src/grouped_moe.hpp`, `src/grouped_moe_kernels.cu`, `tools/grouped_moe_microbench.cpp` from worktree b into `/app/gufo/extensions/nemochonk`; added grouped library build rules to `tools/build-gpu-kernels.sh`; wired `forward.cpp` library loading and `MoeBatch` dispatch. T1 dense BLAS changes from T8 remain in place. No GPU run or commit (GPU slot still occupied).

## Integration details
- `Gpu` loads optional `<kernel_directory>/libnemochonk_grouped_{hip,cuda}.so` on the same ordinal; missing library keeps scalar per-token `kExpertUp/kExpertDown/kExpertReduce` fallback.
- `Scratch` allocates `grouped_ws` with `ComputeGroupedMoeLayout(B=64, topk, experts, latent, expert_dim).total_bytes` when `g.HasGroupedMoe()` and dims divisible by 32.
- `MoeBatch` quantizes `latent` as before, then calls `nc_grouped_moe` once with `GroupedMoeCall` (route ids/weights from `kRoute`, `relu_clamp`, `mxfp8_rounding`); downstream routed norm/up-proj and shared expert remain unchanged.
- Residual T1 `xbf16` scratch and prepack/cast path preserved.

## Build commands (rocbox, CPU-only)
```sh
ssh rocbox 'cd /app/gufo/extensions/nemochonk && sh tools/build-gpu-kernels.sh both'
ssh rocbox 'cd /app/gufo/volumes/gufo-latest/build/release && cmake --build . --target gufo'
```
Both rc=0. Built artifacts:
- `build/libnemochonk_grouped_hip.so` (46,776 B) exports `nc_grouped_moe`, `nc_grouped_moe_error`, `nc_grouped_moe_workspace_bytes`
- `build/libnemochonk_grouped_cuda.so` (1,227,368 B) same symbols
- `build/libnemochonk_{hip,cuda}.so` (980,192 / 1,619,896 B), `build/release/gufo` (109,762,288 B)
- `strings gufo | grep -c "dense backend ROCm"` = 1

## Pending
- Full-model GPU validation/benchmark for T1+T2 (dialog parity vs baselines, startup logs, throughput, MTP parity, 8897 dashboard) when existing Qwen3.8 server releases NVIDIA memory.
- Microbenchmark correctness already verified from T6 audit (ACCEPT-WITH-CAVEATS); main-kernel full-model integration not independently run yet.
