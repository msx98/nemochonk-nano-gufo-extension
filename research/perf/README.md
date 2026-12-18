# NemoChonk verification & benchmark harness (T5)

Worktree: `/app/gufo/worktrees/nemochonk-e` (branch `perf/verification`). No server was launched and no model weights were loaded by T5; all runtime status is **UNRUN**.

## Files

- `test_matrix.md` — full numerical/correctness + performance matrix, tolerances, historical evidence.
- `route_edge_test.cpp` — CPU-only routing edge-case tests (`RouteExperts`).
- `run_nemochonk_perf.py` — reproducible cold-cache PP sweep (64/512/2048/8192), decode 128+, MTP off/on comparison, actual GPU memory/disk-read/residency telemetry, JSON + Markdown output. Runs on rocbox; reuses one loaded process per speculative mode.
- `bench_8897_nemochonk.py` — adapted canonical 8897 three-turn harness for NemoChonk, supports `--speculative off|mtp` (embedded MTP, no separate draft GGUF), archives to `/home/ubuntu/benchmarks/runs.sqlite3` + `runs/<run_id>/` and calls `tools/ingest-gufo.py`.

## Static / CPU checks (already run by T5)

```sh
python3 -m py_compile research/perf/run_nemochonk_perf.py research/perf/bench_8897_nemochonk.py
python3 research/perf/run_nemochonk_perf.py --help
python3 research/perf/bench_8897_nemochonk.py --help
bash -n research/perf/run_bench.sh 2>/dev/null || true
# CPU reference routing test (compile on rocbox or desktop; no GPU/model load):
sh research/perf/run_route_edge_test.sh
```

## Manager validation checklist (in order; one GPU job at a time)

1. Confirm no competing loads/GPU lease holders; check free RAM/swap/disk and idle GPU processes; do not interrupt user inference.
2. Build main + kernels (`ninja gufo_nemochonk_gpu gufo -j4`), verify binary timestamp/revision and `models.ini` flags; keep known-good fallback.
3. Run CPU/static gates: `prefill-kernel-test` (GPU kernel oracle tests), `reference-test`, `prefill-forward-check` (extend to 512/2048/8192 + split/snapshot), `mtp-test`, `route_edge_test`.
4. Run `run_nemochonk_perf.py --spec both --archive` on rocbox (expects ~7 min model load per mode; server load timeout default 900 s; old numbers vary). Verify `results.json`/`summary.md` show: `prompt_n` matches 64/512/2048/8192, `cache_n==0`, completion>=128, MTP off/on identical greedy text, `max_abs_diff`/greedy checks, full residency, disk read deltas near 0, actual ROCm+CUDA memory.
5. Run `bench_8897_nemochonk.py --speculative off` and `--speculative mtp` sequentially (same definition preserved), verify both exit 0 and appear in `/api/runs` dashboard (start dashboard per HANDOVER3 if needed) and SQLite ingest counts.
6. Compare against acceptance: PP2048 >=100 t/s (stretch 200+), TG >=10 t/s (stretch 15+), MTP net TG > off; baseline 21.5/20.04/7.16/6.47. Record measured bottleneck if target missed.
7. Run vision-e2e and disk-cache regression scripts only when relevant changes touch vision/cache/state; verify summary outputs preserved.

## How to measure GPU memory and verify residency

- CUDA: `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits` and `--query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits` (recorded per second by harness; also `run_devices`/manifest).
- ROCm UMA (gfx1151): `/sys/class/drm/card*/device/mem_info_vram_used`, `mem_info_vram_total`, `mem_info_gtt_used`, `mem_info_gtt_total` plus `rocm-smi --showmeminfo vram --json`; host shared memory via `/proc/meminfo` (`MemAvailable`, `SwapFree`) and process `/proc/<pid>/status` (`VmRSS`, `VmSwap`, `VmHWM`).
- Placement: parse server log line `NemoChonk residency: allocated ROCm=<N> MiB CUDA=<N> MiB tensors=<N>`; expected full text off ~43,000 MiB ROCm / 14,848 MiB CUDA, MTP on 45,000 MiB ROCm / 14,848 MiB CUDA (10 CUDA suffix blocks). No fallback path exists in `PlanResident`.
- No streaming: (a) `/proc/<pid>/maps` must not contain the checkpoint path after load; (b) `/proc/<pid>/io` `rchar`/`read_bytes` and `/proc/<pid>/stat` major faults sampled before/after each inference request must have ~0 delta (load-time read is expected; set threshold 1 MiB per request and flag `disk_reads_during_inference`); (c) no `VmSwap` growth; (d) `--cache-ram-bytes 0 --cache-disk-bytes 0` for clean cold-cache perf adds no disk cache; cache correctness is covered by G3/C1/8897.

## Manager command examples (rocbox; run from copied repo or worktree on rocbox)

```sh
# scp/sftp unavailable on rocbox (no /usr/lib/sftp-server); copy via ssh stdin:
for f in run_nemochonk_perf.py bench_8897_nemochonk.py route_edge_test.cpp; do
  ssh rocbox 'mkdir -p /home/ubuntu/benchmarks/perf-tools && cat > /home/ubuntu/benchmarks/perf-tools/'$f research/perf/$f
done
ssh rocbox 'python3 /home/ubuntu/benchmarks/perf-tools/run_nemochonk_perf.py --spec both --archive --out-root /home/ubuntu/benchmarks/runs --results-dir /home/ubuntu/benchmarks/perf-runs'
ssh rocbox 'python3 /home/ubuntu/benchmarks/perf-tools/bench_8897_nemochonk.py --speculative off'
ssh rocbox 'python3 /home/ubuntu/benchmarks/perf-tools/bench_8897_nemochonk.py --speculative mtp'
```

`run_nemochonk_perf.py` accepts `--dry-run` to print resolved server args/prompts without launching (safe static check), `--load-timeout 900`, `--pp-reps`, `--decode-reps`, `--binary`, `--runtime`, `--model`, `--port`, `--cache-dir`, `--no-build-tokenizer`. `--archive` writes the run under `/home/ubuntu/benchmarks/runs/<run_id>/`, inserts a `runs` row (`experiment_id=nemochonk-perf-matrix`), and invokes `tools/ingest-gufo.py`; output JSON/Markdown always written to `--results-dir` or run dir.

## Known limitations / unrun

- T5 did not launch a server or load weights; all GPU measurements, MTP rejection-pattern tests, vision/cache e2e and dashboard ingestion remain **UNRUN**.
- Prompt token calibration was verified by static code/py_compile only; a remote copy/ssh calibration test failed with connection reset and was not retried. Confirm `prompt_n` equals target in the first manager run (harness reports it).
- `run_nemochonk_perf.py` uses `--cache-ram-bytes 0 --cache-disk-bytes 0` and request `cache_prompt=false` for both modes to guarantee cold prompt-cache prefill and identical cache policy; cache/disk-cache correctness is covered separately by C1/G3 and `bench_8897_nemochonk.py` (which preserves profile flags).
- Token calibration requires `/app/gufo/extensions/nemochonk/build/tokenizer-test` (present on rocbox at inspection) or `--build-tokenizer`; if unavailable the harness aborts PP calibration rather than mislabel token counts.
- Current `src/forward.cpp` baseline still has per-token MoE host loop and 64-token `kPrefillChunkTokens`; grouped MoE tests M2/G1 depend on implementation changes. Harness measures end-to-end behavior without assuming optimization internals.
