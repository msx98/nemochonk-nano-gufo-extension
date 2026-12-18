# NemoChonk performance remediation — verification test matrix

Scope: acceptance criteria from `PERFORMANCE_PLAN.md` (baseline commit 9edd947) and operational rules from `HANDOVER2.md` / `HANDOVER3.md`.
Status legend: **UNRUN** = prepared only, no GPU/model load performed by T5.

## A. Numerical / correctness gates (must pass before any perf claim)

| ID | Area | Case / input | Oracle & tolerance | Acceptance | Status |
|---|---|---|---|---|---|
| D1 | Dense GEMM (prefill) | M=1,7,64,512,2048,8192; N/K = real layer projections (gate/up/down/attention/output) | FP32 reference matmul of dequantized MXFP4/BF16/MXFP8 weights (scalar GEMV path or `tools/prefill_kernel_test.cpp` CPU oracle); compare logits and hidden states | `max_abs_diff <= 2e-2` and `mean_abs_diff <= 2e-3` on logits (rel. to logit scale), argmax equal on greedy token, top-5 overlap >=4/5; no NaN/Inf. Not bitwise. Tighten only if noise floor permits. | UNRUN |
| D2 | Dense GEMM shapes | batch edges 1, 15, 16, 63, 64, 65, 256; odd K/N (if kernels tile) | same as D1 | same tolerance; no out-of-bounds / zero rows; non-tile-multiple tails covered | UNRUN |
| D3 | Dense GEMM decode/GEMV | M=1 with quantized MXFP4 and MXFP8 path | scalar reference GEMV | `max_abs_diff <= 2e-2`; argmax match | UNRUN |
| M1 | Grouped MoE routing | `RouteExperts` equal logits/ties, large bias, k=1/top-8/10, sum weights == routed_scale, NaN/Inf rejection | CPU `reference.cpp` + kernel `Op::kRoute` comparison | exact expert id order, weights within 1e-6; tests in `research/perf/route_edge_test.cpp` + kernel `TestRoute` | UNRUN |
| M2 | Grouped MoE batching | B=1, 16, 64, 256; empty experts (experts with 0 assignments), duplicate/ties across tokens, all tokens pick same experts, extreme imbalance (1 expert receives all B*k) | per-token scalar expert Up/Down/Reduce reference vs grouped device path, same latents | logit/hidden tolerance as D1; no loss of token/slot; expert offset table covers all assignments; B=1 equals decode path; empty experts produce no dispatch and no NaNs | UNRUN |
| M3 | MoE quantization | `mxfp8_rounding` true/false, relu_squared clamp boundaries | reference quantize | exact match for quantize, logits tolerance D1 | UNRUN |
| G1 | GDP chunk recurrence | chunks: 64, 512, 2048, 8192 tokens, plus splits at non-multiples (e.g. 1+63, 63+1, 100+412, 2047+1) and single-token vs prefill | sequential `Advance` (or FP32 CPU `reference::GdpHead`) vs `Prefill` | final hidden/logits tolerance D1; GDP state max_abs_diff <= 5e-3 (accumulated); no drift explosion with long chunks; argmax match | UNRUN |
| G2 | Sparse MQA attention | same chunk sizes/splits, positions across 64/512/2048/8192; causal index boundaries | sequential `Advance` reference | logits/hidden tolerance D1; no future-token leak (prefix identical when suffix changed) | UNRUN |
| G3 | Snapshot / restore | `CaptureSnapshot` mid-chunk (after 32, 512, 2048 tokens), restore into fresh session, continue remaining chunk; restore at position 0 and after complete chunk; `Reset` | uninterrupted session logits/hidden; snapshot byte size exact | continuation logits tolerance D1; `position()` restored; Reset positions 0 and deterministic first token; snapshot restore outside position 0 sets `MtpReady()==false` per contract | UNRUN |
| G4 | Chunk boundary split / no-logits | `Prefill(all.first(n), false)` then rest with `true`; `Prefill` with empty span; `Advance` after prefill; context limit rejection | single `Prefill(all, true)`; existing `prefill_forward_check` (must be generalized from 64 tokens) | intermediate returns empty logits and advances position; final matches single-shot; errors on overflow, no silent wrap | UNRUN |
| P1 | MTP rejection offsets | depth 3 (and 1..max), rejection at every offset 0..draft_len-1: target accepts 0,1,2,3 draft tokens; rejected suffix rolled back; next target logits/token equal no-MTP run | no-MTP greedy reference (`--speculative off`) over identical prompt | exact greedy token sequence match for all acceptance patterns; target state GDP/KV/MTP equals no-MTP at each committed prefix; `position()` correct; no full-prompt replay | UNRUN |
| P2 | MTP EOS / cache edge | EOS in target token vs accepted draft; EOS as last draft; rejection with EOS in suffix; stop at max_tokens; snapshot restore then draft; `ResetMtp` | no-MTP greedy reference; cache snapshot/restore continuation | stop returned once, no tokens after EOS, cache state matches no-MTP continuation, `MtpReady()` false after non-zero restore until refreshed, exact greedy match | UNRUN |
| P3 | MTP no-MTP parity | same prompt + greedy params, MTP off vs on, 128+ tokens, multiple seeds/prompts | exact output token/text equality | identical generated tokens/text; usage completion_tokens equal; MTP only adds accepted draft stats | UNRUN |
| C1 | Vision / cache compatibility | real checkpoint vision preprocess/encode test; live text+image request; disk cache save/restore suffix; RAM cache hit; existing `vision-e2e`/`disk-cache` flows | `research/vision-e2e/summary.txt`, `research/disk-cache/summary.txt`, no change vs baseline | vision tower lazy-load and encode pass; text/image HTTP 200; restored prompt vs suffix outputs match; no regression in cache hit tokens; no vision crash when `weights.vision=false` for text-only benchmark | UNRUN |
| R1 | Residency / no streaming | full model text, MTP off and on; placement plan budgets (43,000/14,848 MiB off; 45,000/14,848 MiB on) | `PlanResident` rejects small budgets; server log `NemoChonk residency: allocated ROCm=... CUDA=... MiB`; `/proc/<pid>/maps` no checkpoint mmap after load; `/proc/<pid>/io` `rchar`/`read_bytes` delta during requests | all tensors resident in GPU/ROCm pinned-UMA arenas; no CPU fallback; zero/small disk reads during inference window (`rchar` delta <= 1 MiB per request); no swap growth; total host + GPU memory fits | UNRUN |
| B1 | Build / binary integration | main release `gufo` rebuild includes extension, models.ini profile updated, kernel libs newer than sources | `ninja gufo_nemochonk_gpu gufo -j4`, `git rev-parse HEAD`, binary timestamp | build links clean, main binary timestamp >= sources, models.ini profile matches tested flags; keep known-good fallback | UNRUN |

## B. Performance acceptance (same prompt, greedy, cold prompt cache, fully resident)

| ID | Workload | Measurement | Baseline (plan) | Target / acceptance | Status |
|---|---|---|---|---|---|
| F1 | Cold-cache prefill PP=64 tokens | `timings.prompt_per_second` with `prompt_n` actually prefilled, `cache_n==0` | 21.5 t/s (plan) | report actual + compare; no regression vs baseline | UNRUN |
| F2 | Cold-cache prefill PP=512 tokens | same | — | report actual; comparable to PP=2048 | UNRUN |
| F3 | Cold-cache prefill PP=2048 tokens | same | 20.04 t/s at PP=2201 (plan) | initial >=100 t/s, stretch >=200 t/s | UNRUN |
| F4 | Cold-cache prefill PP=8192 tokens | same | — | report actual; >=100 t/s target, stretch >=200 t/s | UNRUN |
| F5 | Decode 128+ generated tokens | `usage.completion_tokens >= 128`; `timings.predicted_per_second` and wall `completion_tokens/decode_ms` | 7.16 t/s TG (plan) | initial >=10 t/s, stretch >=15 t/s | UNRUN |
| F6 | MTP off vs on | same prompt, temperature=0, seed=42, 128+ generated tokens; usage/timings `draft_tokens`, `draft_tokens_accepted`, `draft_rounds` | 6.47 t/s MTP (plan) | exact greedy output match; net TG speedup > 1.0x; MTP passes target runs saved (`draft_n_accepted > 0`, target passes reduced) | UNRUN |
| F7 | 8897 workload | `/home/ubuntu/benchmarks/definitions/three-turn-8897.json`, 3 turns, seeds 42/43/44, max 256, EOS respected | archived runs in `runs.sqlite3` (historical llama-hy4 20261209) | record actual prompt/generated tokens, cached vs prefilled, TTFT, decode tok/s, memory, swap, disk reads; compare off vs on; archive per HANDOVER2/3 | UNRUN |
| F8 | Memory/placement | per-device memory samples (CUDA + ROCm), load time, RSS, swap, disk reads | full model load ~417-460 s (historical) | full residency, no streaming; report peak/steady memory and actual device placement | UNRUN |

## C. Historical baseline evidence found in repo/rocbox

- `PERFORMANCE_PLAN.md`: 21.5 t/s PP(64), 20.04 t/s PP(2201), 7.16 t/s TG, 6.47 t/s MTP (baseline commit 9edd947).
- `research/prefill-integration/output.log` (64-token check): token path 8731.2 ms (7.33 t/s), chunk path 2977.44 ms (21.495 t/s), exact_equal=1 max_abs_diff=0, split and reset pass.
- `research/mtp-integration/README.md`: MTP test 2081 tensors / 1791.45 MiB, depth 3; full MTP load 460,649 ms; greedy 16-token request produced 22 draft tokens, 7 accepted, 8 draft rounds; acceptance 31.8%; MTP requires 45,000 MiB ROCm budget (44,097.7 MiB ROCm + 13,070.1 MiB CUDA, 10 CUDA suffix blocks).
- `research/vision-e2e/summary.txt`: vision preprocess/encode passed (bytes=3,339,231,232, embeddings=27648); live full-model server not ready after 3:20 during that run (load >3 min).
- `research/disk-cache/summary.txt`: server ready ~417-420 s; request 111 s first run; disk published 119,218,976 bytes; restored prompt/suffix requests completed.
- `run_perf` baseline numbers must be re-measured and archived; do not overwrite prior artifacts or definitions.
