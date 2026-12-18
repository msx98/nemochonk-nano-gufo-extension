# NemoChonk performance remediation goal

Baseline commit **9edd947**. Correctness is necessary, NOT sufficient. The current implementation is a deliberately slow reference, not a performant engine. Stop calling the current serial GEMV loop GEMM or serial MTP verification acceleration.

## Goal and acceptance
On rocbox, with the entire text model resident (no expert streaming or CPU inference), make native Gufo NemoChonk substantially faster. Measure cold-cache prefill at 64, 512, 2048 and 8192 tokens and decode at 128+ generated tokens; report actual GPU placement, memory and timings, MTP off/on, same prompt and greedy parameters. Baseline: 21.5 t/s PP (64), 20.04 t/s PP (2201), 7.16 t/s TG, 6.47 t/s MTP. Initial target >=100 t/s at 2048 PP, >=10 t/s TG, MTP demonstrably improves net TG. Stretch: 200+ PP and 15+ TG. If a target is unattainable after optimizing, provide measured hardware bottleneck and next concrete fix, not a correctness-only pass. Keep vision/cache correctness, no regressions; compare logits with reasonable numerical tolerance/greedy output, not forced bitwise equality across optimized accumulation orders.

## Sequential plan (one GPU job at a time)
1. Run baseline once; use existing 8897 dashboard/harness per HANDOVER2/3; profile dense/expert/GDP/attention and transfers separately with device events, not host launch timings. Record results. No lengthy rediscovery.
2. **Real GEMM first:** src/device_kernels.cu:169 is a row-per-block loop over batch, not tiled GEMM. Replace with actual hardware-accelerated tiled GEMM (cuBLAS/CUTLASS or CUDA tensor-core kernels, hipBLASLt/rocBLAS or gfx1151 WMMA/MFMA as supported). Use FP16/BF16/FP8 with FP32 accumulation, preserve checkpoint quant semantics; prepack quantized weights once at load where appropriate without duplicating the whole model or sacrificing residency. Keep scalar path as correctness reference only. Inspect existing Gufo backend APIs before reinventing. Separate GEMV (decode) from GEMM (prefill). Benchmark and commit.
3. **Real grouped MoE:** src/forward.cpp MoeBatch currently loops over tokens and dispatches expert Up/Down/Reduce per token. Remove host loop. Device-side route histogram/prefix-sum, gather token/expert assignments into contiguous tiles; grouped/block sparse GEMM for expert up; activation/quant; grouped down; scatter weighted reduce. Batch across expert assignments, reuse weight tiles, use fused MXFP4 unpack and hardware matrix instructions as practical. Increase chunk size (64 is too small to expose reuse with 512 experts) subject to scratch/VRAM. No per-expert host sync or per-token kernel dispatch. Benchmark and commit.
4. **Actual chunkwise prefill:** GdpBatch and SparseMqaBatch have serial token loops. GPU chunk recurrence scan/tiled state update and batched causal index/attention, not per-token dispatch. Profile, prioritize largest bottleneck. Preserve state and snapshot semantics; validate against reference.
5. **Decode:** optimize quantized GEMV with coalesced/vectorized loads, warp reductions and fused dequant, minimize launches and CPU-GPU syncs. Measure 128+ generated tokens.
6. **Actual MTP:** runner.cpp DecodeStep calls Advance once per accepted token. Implement one target batched forward for proposed tokens, returning logits for each position; greedy compare shifted logits for longest accepted prefix. Preserve exact target state: rollback rejected suffix using bounded transaction/checkpoint of GDP state, KV length, MTP state; replay accepted prefix only if needed, never full prompt. Validate rejection at every offset, EOS, cache, no-MTP match. MTP isn't done until it saves target passes and has positive end-to-end speedup.
7. Rebuild **main** /app/gufo/volumes/gufo-latest/build/release/gufo on rocbox and the kernel libs after every meaningful change. Keep /app/gufo/models.ini current, native Gufo/router launchable, publish benchmark results per HANDOVER2/3. Commit each validated increment. Keep known-good fallback; no regression to streaming weights.

## Reference algorithm sketches (not drop-in implementations)
```cpp
// Dense: X[B,K], W[N,K], Y[B,N]
// Real GEMM: Y = X * transpose(W), hardware matrix tile dispatch.
// Do NOT implement this as a for(b) loop of GEMVs.
backend.gemm(X, W, Y, B, N, K);
```
```cpp
// Entire route plan computed on device. No host loop over tokens.
route = router_topk(X);                   // [B,10], expert ids + weights
groups = histogram_scan_scatter(route);  // sorted token/slot indices, offsets per expert
H = grouped_mxfp4_gemm(gather(X,groups), Wup, groups.offsets);
H = quantize(relu_squared(H));
Z = grouped_mxfp4_gemm(H, Wdown, groups.offsets);
Y = weighted_scatter_reduce(Z, groups, route.weights);
```
```cpp
// q0 = previous target logits selecting a known first token.
auto candidates = concat(first, draft); // <= 4 tokens
auto tx = target.begin_transaction();
auto logits = target.forward_batch_all_logits(candidates); // one batched layer traversal
size_t keep = 1;
while (keep < candidates.size() &&
       argmax(logits[keep-1]) == candidates[keep]) ++keep;
tx.commit_prefix(keep); // rewind/reconstruct recurrent state and truncate KV for rejected suffix
// logits[keep-1] is next-token distribution; synchronize draft state after rejection.
```

## Execution constraints
Work directly in Build mode; no anonymous agents. Run locally on rocbox-terminal; SSH rocbox only for GPU build/run/profile. Do not compete with existing GPU servers or restart arbitrary services. Check prior vision test state and clean only owned stale test jobs. Avoid repeated seven-minute full-model reloads: reuse a loaded process for multiple benchmarks. Do not claim a speedup without measurement. Update a concise PERF_PROGRESS.md with actual baselines, profile, commits, remaining issues. Read HANDOVER2.md/3.md. Continue until objective acceptance is met or measured blocker documented.

