# T4 batched MTP target verification evidence

Worktree: `/app/gufo/worktrees/nemochonk-d` (branch `perf/mtp-batched`), not committed.
No GPU job, full-model load, or benchmark was run. All verification below is CPU-only.

## Implemented

- `ForwardSession::ForwardBatchAllLogits(tokens, want_logits)` runs ONE batched target layer traversal over candidates, using `StepLayerBatch` and a batched `Gemm` output projection (`[B, vocab]`, batch-major rows copied to `ForwardBatchResult.logits`). It also returns `[B, dim]` final hidden states.
- Transactional API: `ForwardBatchAllLogits` opens a transaction, `CommitPrefix(keep)` commits the accepted prefix (fast path when `keep == B`; otherwise restores bounded checkpoints and replays only the accepted prefix), and `RollbackBatch()` aborts.
- Target state checkpoints: per-GDP-layer recurrent state (history_q/k/v + gdp) and per-sparse-layer KV/index row slices for `[start, start+B)`. Sparse rollback truncates logical position and restores overwritten rows for exact snapshot bytes. MTP row/state is only mutated for the accepted first token before logits; interior accepted MTP steps (`mtp->Step`) are issued after `Keep` is known, so rejected drafts never write MTP rows. Full rollback also backs up/restores the one pending MTP row via new `MtpSession::CaptureRow/RestoreRow`.
- `NemoRunner::DecodeStep` now builds `candidates = [first, valid drafts...]`, calls `ForwardBatchAllLogits`, derives `ForwardVerifyPlan` via `PlanForwardVerify` (greedy sampler per row, shifted comparison, EOS stop before committing draft, max_tokens cap), copies logits of `keep - 1` as next distribution, and commits only that prefix. Draft rounds/tokens/accepted/accounting, EOS, first-token stop, invalid draft handling, and no-MTP/non-greedy fallback are preserved.
- New CPU test `tools/mtp_batch_test.cpp`: rejection at every offset, full acceptance, EOS at every offset, max_tokens cap, single-token/no-MTP-equivalent plan, and synthetic transaction prefix/cache/GDP equivalence (commit after rollback/replay at every accepted length).
- New gated full-model test `tools/mtp_batch_model_check.cpp` (requires `NEMOCHONK_ALLOW_FULL_MODEL=1` + approved GPU slot; NOT run): exact snapshot equality per commit prefix and per full rollback, MTP on/off, Draft/rejection snapshot equality.

## Files modified

`src/forward.hpp`, `src/forward.cpp`, `src/mtp.hpp`, `src/mtp.cpp`, `src/runner.cpp`, `tools/mtp_batch_test.cpp`, `tools/mtp_batch_model_check.cpp`, `research/mtp-batched/evidence.md`.

## API / state contract for merge with T1 dense changes

- `forward.hpp` adds `kMaxBatchTokens = 8`, `ForwardBatchResult {tokens, logits[B*vocab], hidden[B*dim]}`, `ForwardVerifyPlan`, `PlanForwardVerify`, and `ForwardSession::{ForwardBatchAllLogits, CommitPrefix, RollbackBatch}`.
- `forward.cpp` grows `Scratch::logits` to `kMaxBatchTokens * c.vocab` (8 MiB at vocab 262144/device with output); `RunBatchCore` uses `model.Gemm(current, s, "output", s.x.ptr(), s.logits.ptr(), B)` expecting batch-major `[B, rows]` output and `Quant` scratch `B * cols <= s.quant.size/4`. T1 must preserve `Gemm` batch-major output indexing and keep `Scratch::quant` sized for `Batch<=8` columns.
- `ForwardBatchAllLogits` requires no active transaction and `tokens.size() <= kMaxBatchTokens`, `pos + B <= context`; `position()` stays at pre-batch value until `CommitPrefix`. On partial kernel failure `valid=false` forces Reset (same convention as Advance/Prefill).
- Rollback invariant: after `CommitPrefix(keep)` or `RollbackBatch`, target snapshot bytes match sequential `Advance`/rollback for GDP, sparse KV/index rows, MTP KV/index rows, pending metadata, `final_hidden`, and `pos`. MTP interior steps run only for accepted interior tokens; `pending_hidden/position` come from `hidden[keep-1]`.
- `mtp.hpp` adds `MtpSession::kRowBytes = 528 + 132` and `CaptureRow/RestoreRow(position, span)`; mtp.cpp adds `Gpu::UploadAt/DownloadAt`.

## Commands and results

```
cd /app/gufo/worktrees/nemochonk-d
c++ -std=c++23 -O2 -I src -I /app/gufo/volumes/gufo-latest/include \
  -I /app/gufo/volumes/gufo-latest -I /opt/rocm/include \
  tools/mtp_batch_test.cpp -o build/mtp_batch_test
./build/mtp_batch_test
```
Result: all PASS, `MTP BATCH TEST PASS` (TEST_RC=0): 4 reject/accept offsets, full_acceptance, 3 eos_offset, max_tokens_cap, single_token_no_mtp_equivalence, 4 transaction_prefix_equivalence.

Syntax compile of production units and gated tool with:
```
c++ -std=c++23 -O2 -Wall -Wextra -I src \
  -I /app/gufo/volumes/gufo-latest/include -I /app/gufo/volumes/gufo-latest \
  -I /app/gufo/volumes/gufo-latest/build/release/sdk/include -I /opt/rocm/include \
  -D__HIP_PLATFORM_AMD__ -I /app/gufo/volumes/gufo-latest/src/ext/public-include \
  -I /app/gufo/volumes/gufo-latest/src -fsyntax-only src/<file>.cpp
```
`forward.cpp rc=0`, `mtp.cpp rc=0`, `runner.cpp rc=0` (only pre-existing missing-field-initializer warning in runner.cpp:479), `tools/mtp_batch_model_check.cpp rc=0`.

## Performance rationale / limitations / blockers

- Before: DecodeStep called `Advance` once for first plus once per accepted draft (each a serial target pass and separate output GEMV). After: one batched layer traversal and one batched output projection per speculative round; typical full acceptance replaces 4 target passes with 1 traversal + 1 bounded checkpoint/replay-free commit.
- Rejection path costs one batched traversal + checkpoint restore + replay of only the accepted prefix (<=3 tokens), never full prompt.
- Checkpoint cost per round is bounded: GDP recurrent state per GDP layer (~0.97 MiB/layer for Nano dimensions) plus `B` KV/index rows per sparse layer; currently transferred via host Download/Upload. Next concrete optimization (follow-up): device-to-device copy/restore kernel or per-token GDP checkpoint to avoid host UMA/PCIe roundtrips.
- `StepLayerBatch`/`Gemm` still use the existing row-block GEMM; T1's dense GEMM replacement should apply unchanged because the batch calls `Gemm` for every dense/MoE/output matrix and per-token loops remain only in GDP conv/gdp recurrence, sparse attention, and MoE experts.
- No speedup is claimed: no GPU run/measurement was performed. Blockers: GPU slot approval required for `NEMOCHONK_ALLOW_FULL_MODEL=1 tools/mtp_batch_model_check` and for any benchmark; full-model test also needs checkpoint path and kernel dir on rocbox.
- Merge note: T1 may touch `forward.cpp` Scratch/Gemm/Prefill regions; conflict resolution should keep `Scratch::logits` batch capacity, `Gpu::DownloadAt`, `RunBatchCore`, checkpoint helpers, and the new ForwardSession methods.
