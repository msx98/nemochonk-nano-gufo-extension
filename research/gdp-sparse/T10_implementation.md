# T10: chunkwise GDP + sparse MQA batching implementation (worktree `nemochonk-c`, branch `perf/gdp-sparse`)

Uncommitted working-tree changes based on 67f3bca. No GPU execution/commit (GPU slot occupied by existing Qwen3.8 server).

## Changes
- `src/device_kernels.hpp`: added ops `kConvBatch`, `kGdpChunk`, `kGatedRmsBatch`, `kIndexScoreBatch`, `kTopKBatch`, `kAttentionBatch`.
- `src/device_kernels.cu`:
  - `conv_batch`: one launch per conv tensor, thread per channel, batch loop with register history (preserves old history splice when B<conv-1 and writes history once).
  - `gdp_chunk`: one launch, block per (head,value-dim), serial token recurrence in registers; exact keep/householder arithmetic order; per-token q/k/v/beta/decay layouts.
  - `gated_rms_batch`: one launch grid (heads,B), two-pass in-place, shared weight per head across tokens.
  - `cache_write`: extended with n[4]=B,n[5]=base_pos; `blockIdx.y` token, row=base_pos+y, per-token source offset, E4M3/scales unchanged; old single-token call unchanged.
  - `index_score_batch`: warp-per-row 4-head weighted ReLU score, per-token base_pos/len causal masking, scores stride.
  - `topk_batch`: one CTA per token, 4-pass 8-bit radix select on float order key, gather top-k with deterministic bitonic sort by score desc / index asc; skips len<=topk.
  - `attention_batch`: one CTA per (head,token), shared indices/scores, warp-per-row QK^T, two-pass softmax matching scalar order, V accumulation in selected order.
- `src/forward.cpp`: Scratch allocates `scores_batch` `[B*context]` and `selected_ids` `[B*topk]` for sparse; `GdpBatch` dispatches batched conv/norm/GDP/gatedRMS; `SparseMqaBatch` dispatches batched cache write, index score, top-k, attention; decode single-token paths untouched.
- `tools/prefill_forward_check.cpp`: relaxed exact bitwise check to max-abs/relative tolerance + argmax equality; 70-token test adds chunk-boundary split at 64 alongside split at 32.

## Build/compile checks (rocbox CPU-only)
```sh
ssh rocbox 'cd /app/gufo/worktrees/nemochonk-c && sh tools/build-gpu-kernels.sh both'
```
rc=0: built `build/libnemochonk_hip.so` (1,001,168 B) and `build/libnemochonk_cuda.so` (1,687,416 B) with new ops.
`hipcc -x c++ ... -c src/forward.cpp -o build/forward-t10.o` rc=0 (no warnings after removing unused locals).
`hipcc ... -fsyntax-only tools/prefill_forward_check.cpp` rc=0.

## Pending / risks
- Full-model GPU validation (prefill_forward_check, dialog parity, throughput) requires free GPU slot; cannot verify kernels yet.
- Batch path assumes checkpoint-fixed geometry (`gdp_qk_dim==128`, `conv<=17`, `kv_heads==1`, `index_dim==128`, `heads<=4`, `topk==2048` power-of-two). These match `checkpoint.cpp` validation for NemoChonk; a generic-config fallback was not added.
- Batched sparse attention/score reductions use warp-tree order rather than scalar block-tree order; tolerated by planned numerical check, expected small logit deltas.
