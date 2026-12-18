# T4b batched MTP prompt prefill — implementation brief

This brief distills the killed T4b worker's code-reading findings and design pseudocode. It is a starting point, not proof: verify current source before editing.

## Scope and ownership

- Worker owns `src/mtp.hpp`, `src/mtp.cpp`, new/updated CPU tests under `tools/`, and notes under `research/mtp-batched/`.
- Do NOT edit `src/forward.cpp` (manager-owned, has concurrent T1/T9/T10/T4 integration). Produce the exact call-site patch for the `Prefill` per-token `mtp->Step` loop and report it to the manager.
- No commits. Do not run GPU jobs; no free GPU slot. CPU-only compile/syntax checks and CPU tests now; GPU validation is pending.
- Do not mark complete from code review/compilation alone. Report concrete diff, test results, and pending GPU/parity checks.

## Required behavior

`ForwardSession::Prefill` currently runs a per-token MTP prompt-prefill loop equivalent to:

```cpp
for (std::size_t t = 0; t + 1 < B; ++t)
  mtp->Step(hidden_batch + t * dim, tokens[done + t + 1], pos + done + t,
            false, false, false);  // compute_token=false during prompt prefill
```

(Verify exact loop bounds/arguments in current `src/forward.cpp`.) The last target hidden row of a chunk is retained by `forward.cpp` as pending; `FillPendingMtp` processes that pending row later using the next token. `PrefillBatch` must process only the rows passed to it and must NOT mutate pending hidden/position state.

Replace per-token dense projections, sparse MQA, and MoE with real batched kernels using existing `device_kernels` ops. B rows, positions `first_position..first_position+B-1`:
- Row t input hidden is `target_hidden[t]` (trunk final hidden `h` at `first_position+t`).
- Row t shifted token is `shifted_tokens[t]` (token at `first_position+t+1`).
- Row t writes MTP KV/index cache row `first_position+t` and attends causally over rows `0..first_position+t`, including any already-written prefix rows.
- Skip lm_head/logits and speculative draft tokens during prompt prefill.
- Preserve session cache semantics exactly vs repeated `Step()` (shifted token/cache/index rows, causal length, pending untouched).

## API design (from killed worker)

In `src/mtp.hpp`:

```cpp
// Batched prompt prefill. Rows share one host upload and no per-token host
// round trip through projections, sparse attention or MoE. Row t consumes
// target_hidden row t and shifted_tokens[t], writes MTP KV/index cache row
// first_position + t, causal over 0..first_position + t. Matches repeated Step
// calls. batch_rows must be <= kMaxPrefillBatch. Does not touch lm_head or
// pending state.
void PrefillBatch(std::span<const float> target_hidden_batch,
                  std::span<const std::uint32_t> shifted_tokens,
                  std::size_t first_position, std::size_t batch_rows);
static constexpr std::size_t kMaxPrefillBatch = 64;
bool GroupedMoeAvailable() const noexcept;  // expose backend vs scalar fallback
```

Also expose grouped-MoE backend/fallback state (on `MtpModel`/`MtpSession`) as required; do not silently fall back when grouped library is missing. Validate sizes: `batch_rows >= 1 && <= kMaxPrefillBatch`, hidden span >= `batch_rows*dim`, shifted_tokens span >= `batch_rows`, `first_position + batch_rows <= context`, all tokens < embed_rows, positions in order.

## Per-step MTP semantics to batch

For each row/position P, scalar `Step` does:
1. `embed(next_token)` via `kEmbed` then RMSNorm `mtp_norm_e`.
2. RMSNorm `mtp_norm_h` of hidden input.
3. `concat = [embed_normed, hnorm]` length `2*dim`.
4. `mtp_linear` GEMV concat -> `residual` (weight shape `{dim, 2*dim}`).
5. RMSNorm `mtp_layers.0.shortcut_moe_pre_norm` -> `shortcut`; RMSNorm `mtp_layers.0.attention_norm` -> `x`.
6. Sparse MQA at position P: project q/k/v and indexer, write KV/index caches at row P, score/topk/attention over length P+1.
7. `residual += update`; RMSNorm `mtp_layers.0.ffn_norm` -> `x`.
8. MoE: `gate(shortcut)`, route, routed down_proj(shortcut), quantize latent, experts up/down/reduce, routed_expert_norm, routed_expert_up_proj; shared experts from `x` (w1, relu2, w2); add; `residual += update`.
9. RMSNorm `mtp_layers.0.mtp_norm` -> final hidden (not needed for forward pending, but cache rows/output contract must match).
10. lm_head logits/argmax only if compute_token; skipped in prompt prefill.

Verify exact matrix/prefix names and norms against current `mtp.cpp`.

## Kernel / numeric design findings

- Available batch ops in `device_kernels.hpp`: `kGemm`, `kGmv`, `kNorm`, `kEmbed`, `kAdd`, `kRoute`, `kRelu2`, `kCacheWrite` (batched dims), `kIndexScoreBatch`, `kTopKBatch`, `kAttentionBatch`, `kQuantRound`/`Quant`, `kCastBf16`, etc.
- `kEmbed` takes one scalar token (`n[2]`), no batched token-ID gather. Accepted approach: per-token `kEmbed` kernel launches (no host compute/sync loop) writing row t into batch buffer/concat layout. Document this; all expensive stages must be batched. If embed device differs, allocate `B*dim` staging on embed device and do one download+upload per chunk, not per-token sync.
- `kNorm` supports `groups=B`, `width=dim`, `n[3]!=0` broadcasts affine weights across rows. For batched norms use `{width, B, layer_norm?1:0, 1}` and eps in `f[0]` (`c.norm_eps` except q_input_norm/k_norm LayerNorm eps `1e-6f`). Scalar MTP Norm used `n[3]=0`; batch must use `1`.
- Concat layout `[B, 2*dim]`: interleaving issue for `[embed | hnorm]` per row. Options the worker evaluated: per-token embed launch directly into `concat + t*2*dim`, per-token hnorm norm launch into `concat + t*2*dim + dim`; or two GEMMs impossible without strided weight view. Choose clean correct implementation (per-row norm launches acceptable only for cheap elementwise setup; projections/attention/MoE must be batched).
- `GemmBatch`:
  - MTP weights start with `mtp_` and are skipped by forward's prepack loop: they retain raw BF16 + `qscale_weight` and need on-the-fly MXFP8 weight rounding.
  - When `scales && options.mxfp8_rounding`: `Quant(x, quant, B*cols)` (32-group) then `kGemm` with 4th pointer `scales->ptr` (dispatch -> `gemm_scalar` with per-32 weight rounding; matches scalar `kGemv` scales path). Check cols%32==0, quant capacity.
  - Otherwise: `kCastBf16(x, xbf16, B*cols)` then `kGemm` with `scales=nullptr` (dense BLAS BF16 path), accepting the same tolerance behavior as target prefill.
  - `kGemm` dims `{rows, cols, B}`, batch-major output `[B, rows]`. Quant scratch must hold `B*max(2*dim, latent, expert_dim)` floats; xbf16 must hold `B*max(dim,2*dim,qdim,kvdim,latent,expert_dim)` BF16.
- `output.weight`: target prepack includes `output.weight` (not prefixed `mtp_`), and scalar MTP lm_head `kGemv` passes `nullptr` scales (already prepacked once). Do NOT apply another quantization; prompt prefill skips lm_head entirely. `tok_embeddings.weight` is also skipped from prepack.
- `SparseMqaBatch` pseudocode (mirror forward target batch path with `mtp_layers.0.attention.` and `indexer.` prefixes):
  - `GemmBatch(wq,x->q)`, `wk->k`, `wv->v`
  - LayerNorm `indexer.q_input_norm` x->ik; `GemmBatch(indexer.wq_b, ik->iq)`; `GemmBatch(indexer.wk, x->ik)`; `GemmBatch(indexer.weights_proj, x->iw)`; LayerNorm `indexer.k_norm` ik->ik eps 1e-6
  - Quant iq over `B*index_heads*index_dim` with width/group `128`, eps `1e-10f` (verify current quant op args)
  - `kCacheWrite` batched dims `{head_dim, 2, kKvRow, 0, B, first_position}` with k/v/kv pointers; index cache `{index_dim, 1, kIndexRow, 0, B, first_position}` eps `1e-10f`
  - `kIndexScoreBatch` dims `{index_heads, index_dim, kIndexRow, context(stride), B, first_position}`
  - if `first_position + B > topk`: `kTopKBatch` `{topk, context, B, first_position}`
  - `kAttentionBatch` `{head_dim, kKvRow, heads, B, first_position, topk}`
  - `GemmBatch(wo, mix->update)`
  - Check exact current kernel dim conventions against forward.cpp `SparseMqaBatch`.
- Grouped MoE:
  - Add optional grouped library loading to MTP `Gpu` mirroring forward.cpp: load `options.kernel_directory / ("libnemochonk_grouped_hip.so"|"libnemochonk_grouped_cuda.so")`, symbols `nc_grouped_moe`/`nc_grouped_moe_error`, try/catch reset; add `HasGroupedMoe()`/`GroupedMoe(GroupedMoeCall)`; expose availability.
  - Allocate `grouped_ws` once via `gpu::ComputeGroupedMoeLayout(B, active_experts, experts, latent, expert_dim)` when loaded and dims aligned (latent/expert_dim %32==0).
  - `MoeBatch`: gate GemmBatch, `kRoute` dims `{experts, active_experts, B}` with router biases and routed_scale; down_proj GemmBatch; Quant latent `B*latent` if mxfp8_rounding; if grouped_ws valid call `GroupedMoeCall` with `experts=model.expert_table`, route ids/weights, latent in/out, workspace, B/topk/expert_count/latent/expert_dim/relu_clamp/mxfp8_rounding; else per-token scalar expert fallback (existing kernels/workspace, no host sync) and document fallback.
  - routed_expert_norm NormBatch; routed_expert_up_proj GemmBatch; shared_experts.w1 GemmBatch into batch hidden, kRelu2 `{expert_dim*B}` with relu_clamp, w2 GemmBatch; kAdd update+routed; residual add dim*B.
- Batch buffers needed (size B=kMaxPrefillBatch=64): embed/hnorm/residual/shortcut/x/update/routed Batches `B*dim`; concat `2*B*dim`; q/mix `B*qdim`; k/v `B*kvdim`; latent `B*latent`; ik `B*max(dim,index_dim)`; iq `B*index_heads*index_dim`; iw `B*index_heads`; route_logits `B*experts`; route_ids/weights `B*active_experts`; scores `B*context` (score stride=context); selected_ids `B*topk`; hidden batch for shared experts `B*expert_dim`; grouped_ws; expand quant/xbf16.
- Potential memory: scores batch 64*context floats (32 MiB at 131072) is large; verify actual context/model config and choose allocation safely. Do not duplicate residency/stream `V` or expert weights.

## Tests and reporting required now

1. Implement mtp.hpp/mtp.cpp changes.
2. Add CPU test(s) that compile/run without GPU, e.g. `tools/mtp_prefill_batch_test.cpp` or extend existing testing: API validation/bounds, shifted token/cache/index semantics and causal lengths vs repeated `Step`, pending-state untouched, batch rows >64 rejected, offsets/partial chunks, grouped fallback availability behavior.
3. Compile/syntax-check production units and test with the project's include flags (see `research/mtp-batched/evidence.md` for command pattern). Report exact commands and rc.
4. Write/update `research/mtp-batched/evidence.md` or a T4b notes file with diff summary, semantic invariants, tests, known limitations, and pending GPU checks (`mtp_batch_model_check`, full-model parity/throughput when slot free).
5. Report exact proposed `forward.cpp` patch to manager: `mtp->PrefillBatch(hidden.first((B-1)*dim), tokens.subspan(1), pos+done, B-1)` or verified equivalent, plus any needed handling when B==1 / MTP inactive.
6. Do not claim completion based on compile/review alone; explicitly list pending GPU validation and any unresolved parity risks.
