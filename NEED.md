# Gufo / NemoChonk — Performance Optimization
## Objective
We are implementing and optimizing a native Gufo backend for Mistral NemoChonk-Nano-95B-A7B-Preview on our heterogeneous CUDA/ROCm workstation.
The model must remain fully resident during inference. Our primary outstanding problems are slow prefill and inefficient speculative decoding.
First, please commit the current Gufo implementation. Inspect the existing changes before committing, preserve unrelated work, and continuously update the main Gufo build throughout experimentation.
## Environment
- AMD Strix Halo GPU: 32 CUs.
- NVIDIA RTX 4070 Ti Super: 16 GiB, connected over OCuLink PCIe 4.0 x4.
- System RAM: 64 GiB.
- CUDA and ROCm must be optimized independently where their hardware characteristics differ.
- Use rocbox-terminal for editing and general work.
- Use SSH into rocbox for GPU compilation and execution.
- Both environments share their underlying filesystem.
Important paths:
- Gufo root: `/app/gufo`
- NemoChonk extension: `/app/gufo/extensions/nemochonk`
- Main Gufo checkout: `/app/gufo/volumes/gufo-latest`
- Main executable: `/app/gufo/volumes/gufo-latest/build/release/gufo`
- Runtime wrapper: `/app/gufo/gufo-runtime.sh`
- Production configuration: `/app/gufo/models.ini`
- Model: `/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`
- Benchmark dashboard: `http://rocbox:8787/`
- Progress notes: `PERF_PROGRESS.md`
Read the existing HANDOVER files for additional machine-specific information.
## Current Performance
We increased the prefill batch size from 64 to 1024, approximately doubling prefill throughput.
| Prefill | Batch 64 | Batch 1024 | Speedup |
|---|---:|---:|---:|
| PP64 | 49.35 | 59.90 | 1.21x |
| PP512 | 79.63 | 160.92 | 2.02x |
| PP2048 | 76.00 | 163.74 | 2.15x |
| PP8192 | 72.70 | 148.40 | 2.04x |
All rates are in tokens/sec.
Decode:
| Metric | Previous build | Current build |
|---|---:|---:|
| MTP off | 9.74 | 9.64 |
| MTP on | 4.43 | 8.33 |
| Draft acceptance | 90.3% | 89.3% |
164 tok/s still suggests substantial kernel inefficiency rather than simply a hardware limitation.
Qwen3.8 Flash Next achieves approximately 1000 tok/s in our comparison, and other implementations reportedly achieve approximately 3000 tok/s.
Our initial optimization targets are:
- Prefill: 1000 tok/s.
- Decode: at least 15 tok/s.
These are targets, not demonstrated hardware limits.
## 1. Prefill Bottlenecks
### 1.1 Grouped MXFP4 MoE kernels
This is the strongest initial suspect.
NemoChonk has:
- 95.2B total parameters.
- 6.7B active parameters.
- 512 routed experts.
- 10 active experts per token, plus one shared expert.
- MXFP4 routed expert weights.
Average token assignments per expert, assuming uniform routing:
| Batch size | Average assignments per expert |
|---:|---:|
| 64 | 1.25 |
| 256 | 5 |
| 512 | 10 |
| 1024 | 20 |
| 2048 | 40 |
Efficiently utilizing matrix cores with such small, irregular matrices is critical.
Earlier isolated grouped MXFP4 kernel benchmarks:
| Backend | Batch | Runtime | Throughput |
|---|---:|---:|---:|
| CUDA | 256 | 27.5 ms | 1170 GFLOPS |
| HIP / rocWMMA | 256 | 92.7 ms | 347 GFLOPS |
Neither result is impressive for our hardware, particularly ROCm.
Inspect:
- Matrix tiling and padding overhead.
- Actual token assignment distributions across experts.
- Expert grouping, sorting and dispatch.
- Weight reuse across rows and workgroups.
- Repeated reads of packed MXFP4 weights.
- Quantization scale loading and unpacking.
- Matrix-core utilization.
- Global memory traffic for intermediate activations.
- Opportunities to fuse gate/up/down operations.
- Whether unsupported cases silently fall back to token-by-token execution.
- Whether grouped GEMM execution actually amortizes weight reads.
Keep expert weights resident in their packed representation. Do not expand the entire model to BF16.
### 1.2 GDP and sparse attention
Mistral uses specialized chunkwise GDP and sparse MQA kernels.
Upstream implementations:
| Operation | Blackwell | Hopper |
|---|---|---|
| MXFP4 MoE | FlashInfer CuTe-DSL W4A8 | Humming |
| GDP | cuDNN Frost | FLA |
| Sparse MQA | FlashMLA | Triton |
Use these implementations as algorithmic references, but do not assume their hardware-specific kernels can run directly on our GPUs.
Inspect our implementation for:
- Sequential work remaining inside prefill chunks.
- Unnecessary synchronization between rows.
- Repeated state reads or writes.
- Inefficient recurrent-state updates.
- Sparse index-score construction.
- Top-k sorting and selection.
- Excessively large intermediate attention-score buffers.
- Excessive kernel launches.
References:
- https://github.com/mistral/Mistral5-NemoChonk-Preview
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
### 1.3 Pinned UMA memory access
ROCm-resident weights use pinned UMA memory.
Measure whether our ROCm kernels achieve reasonable bandwidth when accessing those weights.
The low dedicated VRAM usage reported by amd-smi does not necessarily indicate that weights are not resident.
Inspect system memory, GTT, and model residency:
```bash
watch -n1 'grep -H . /sys/class/drm/card*/device/mem_info_{vram,gtt}_used; free -h'
```
Determine:
- Actual achieved memory bandwidth.
- Whether accesses are coalesced.
- Whether weights are unnecessarily reread.
- Whether any hidden staging copies occur.
- Whether memory access latency is effectively hidden.
Weight residency alone does not establish efficient memory utilization.
### 1.4 Required effective compute
Using a rough estimate of two FLOPs per active parameter:
| Prefill throughput | Effective compute |
|---|---:|
| 164 tok/s | 2.2 TFLOPS |
| 500 tok/s | 6.7 TFLOPS |
| 1000 tok/s | 13.4 TFLOPS |
| 3000 tok/s | 40.2 TFLOPS |
This is approximate, not complete model FLOP accounting.
1000 tok/s is a reasonable optimization target for our combined hardware, although not a guaranteed achievable rate.
### 1.5 Hardware-aware dispatch
Do not select arbitrary thread or workgroup counts.
The AMD GPU has 32 CUs. CUDA and ROCm have different hardware specifications and must not share assumptions about execution resources.
Query device properties at runtime and account for:
- CU/SM count.
- Warp/wavefront width.
- Resident workgroups.
- Register pressure.
- Shared memory/LDS usage.
- Occupancy.
- Matrix instruction capabilities.
Consider whether MTP requires concurrent execution resources, but do not arbitrarily reserve resources without measuring the benefit.
## 2. MTP Decode Bottleneck
The latest MTP benchmark:
- Generated tokens: 128.
- Draft tokens proposed: 103.
- Draft tokens accepted: 92.
- Acceptance rate: 89.3%.
- Ordinary decode: 9.64 tok/s.
- Speculative decode: 8.33 tok/s.
MTP is currently 13.5% slower than ordinary decoding, although nearly twice as fast as our previous MTP implementation.
The acceptance rate is excellent. The problem is computational overhead, not prediction quality.
Assuming one additional target token per verification round, we are approximately generating 3.56 tokens per verification round.
| Target | Average round latency |
|---|---:|
| Current | 427 ms |
| Break even | 369 ms |
| 12 tok/s | 296 ms |
| 15 tok/s | 237 ms |
| 20 tok/s | 178 ms |
Verify the estimated round count against actual `draft_rounds` telemetry.
### Required investigation
Measure these separately:
1. MTP draft generation.
2. Draft token selection.
3. Batched trunk verification.
4. Verification logit selection.
5. Transaction-state capture.
6. Rollback and replay of rejected rows.
7. CUDA/ROCm transfers.
8. GPU synchronization and host waits.
Investigate:
- Whether trunk verification actually executes efficiently batched operations.
- Whether every draft incurs unnecessary synchronization.
- Whether entire vocabulary logit vectors are transferred to the host.
- Whether MTP weights are optimally placed.
- Whether trunk verification unnecessarily rereads expert weights.
- Whether rollback copies substantially more state than necessary.
- Opportunities for concurrent execution or overlapping transfers.
- Whether draft generation performs avoidable work.
## 3. Staged Optimizations
Review:
`/app/gufo/extensions/nemochonk/build/next-low-hanging/next.patch`
This patch contains staged work on:
- Parallel expert routing for the 512-expert router.
- Stable expert selection.
- Device-side argmax.
- Returning a four-byte selected token instead of transferring approximately 1 MiB of logits.
- Hardware-aware dispatch sizing.
It was not GPU-validated or applied during the previous session.
Review its compatibility with the current source and integrate the useful portions based on profiling results.
Do not blindly apply stale patches or overwrite unrelated changes.
## 4. Profiling Methodology
Profile before changing the batch size again.
Measure GPU execution time separately for:
| Component | Required measurements |
|---|---|
| Dense GEMMs | Runtime, achieved FLOPS |
| Expert routing | Runtime, launch count |
| Expert grouping | Runtime, actual group sizes |
| Grouped expert GEMMs | Runtime, achieved FLOPS |
| GDP | Runtime per layer |
| Sparse attention | Runtime per layer |
| Cross-device transfers | Bytes and runtime |
| Logits and argmax | Runtime and transferred bytes |
| Synchronization | Actual host wait time |
| MTP | Draft, verify, rollback separately |
Use CUDA and HIP events with deferred collection where possible.
Do not introduce a GPU synchronization after every kernel merely to measure it.
The component timings should reconcile with overall wall-clock execution time, accounting for concurrent operations.
Profile actual full-model inference, not just isolated kernels.
My strongest suspicion is the grouped MoE implementation, but this has not yet been verified against the latest run's trace.
Optimize whichever component consumes most of the wall time.
## 5. Benchmark Configuration
Use a context size of 131072 tokens, including for benchmarks. The production profile has already been changed to this size by the user.
Maintain:
- Prefill batch size: 1024 initially.
- Benchmark disk cache: 1 GiB.
- Production disk cache: 8 GiB.
- Existing reasoning and tool-calling configuration.
- Lazy-loaded vision.
- Fully resident model weights.
Preserve these features without spending time independently testing or implementing them as part of this optimization task.
The production model path is:
`/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`
The path in models.ini should point there. Do not globally rewrite benchmark defaults; pass the new model path explicitly when running a benchmark.
If the larger context creates memory pressure, investigate the actual memory footprint and placement rather than silently reducing the context size.
### Main build
Continuously rebuild the main Gufo executable:
```bash
ssh rocbox 'cd /app/gufo/volumes/gufo-latest/build/release && cmake --build . --target gufo -j2'
```
Validate the router configuration as needed:
```bash
cd /app/gufo && python3 router.py --validate
```
The user must always be able to launch the latest functioning implementation through the regular Gufo configuration.
### Performance matrix
Harness:
`/app/gufo/extensions/nemochonk/research/perf/run_nemochonk_perf.py`
Example benchmark:
```bash
ssh rocbox 'set -e; trap "s6-svc -u ~/.local/state/gufo-router" EXIT; s6-svc -d ~/.local/state/gufo-router; sleep 5; cd /app/gufo/extensions/nemochonk; NEMOCHONK_PREFILL_BATCH=1024 NEMOCHONK_TRACE=1 python3 -u research/perf/run_nemochonk_perf.py --model /home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview --context 131072 --disk-cache-bytes 1073741824 --spec both --pp-reps 1 --decode-reps 1 --decode-tokens 128 --archive' 2>&1 | tee ~/nemochonk-perf.log
```
Verify that the existing production model has actually unloaded before starting a benchmark requiring both GPUs.
Qwen previously reloaded automatically after an ordinary unload, necessitating stopping the router supervisor temporarily.
The user authorized evicting Qwen for NemoChonk benchmarking.
Restore the router when the benchmark exits.
### Canonical benchmark
Also use the established three-turn 8897 benchmark:
`/app/gufo/extensions/nemochonk/research/perf/bench_8897_nemochonk.py`
Use the equivalent 131072 context, new model path, and 1 GiB disk-cache configuration.
Retain the canonical workload. Do not replace it with synthetic microbenchmarks.
## 6. Benchmark Artifacts
Dashboard:
http://rocbox:8787/
Earlier 64-token batch run:
`/home/ubuntu/benchmarks/runs/nemochonk-perf-20261218-085714`
Latest 1024-token batch run:
`/home/ubuntu/benchmarks/runs/nemochonk-perf-20261218-094203`
Relevant artifacts:
- `summary.md`
- `results.json`
- `server-off.log`
- `server-mtp.log`
- `server.log`
- `trace-off.jsonl`
- `trace-mtp.jsonl`
- `memory-off.jsonl`
- `memory-mtp.jsonl`
- `requests.jsonl`
- `responses.jsonl`
- `manifest.json`
- `status.json`
The performance harness exposes the active server log through `server.log` during the run and combines the logs at completion.
Inspect the latest archived traces before introducing further major changes.
## 7. Execution Plan
1. Commit the current Gufo implementation.
2. Inspect the latest benchmark archive and relevant hot paths.
3. Instrument full-model prefill.
4. Identify and optimize the dominant prefill bottleneck.
5. Review the staged routing and argmax optimizations.
6. Instrument MTP draft generation, verification, rollback and synchronization.
7. Reduce speculative verification-round latency below the break-even point, then work toward 237 ms.
8. Benchmark each meaningful optimization independently.
9. Experiment with batch sizes only after obtaining the component-level timing breakdown.
10. Continuously update the main Gufo build and maintain reproducible benchmark records.
11. Commit completed, integrated improvements.
## Definition of Done
Do not mark an optimization complete merely because an isolated kernel test passes.
An optimization is complete when it is integrated into actual inference, correctness is preserved, the main Gufo build is updated, and real-model benchmarks demonstrate its effect.
Focus on measured performance improvements rather than expanding the scope of the task.
