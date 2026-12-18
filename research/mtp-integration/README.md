# Native T3 MTP integration evidence

## Build

On rocbox:

```sh
cd /app/gufo/volumes/gufo-latest/build/release
ninja gufo_nemochonk_gpu gufo -j4
```

The target compiled `src/mtp.cpp`, `src/forward.cpp`, and `src/runner.cpp`,
linked `libgufo_nemochonk_gpu.a`, and linked the `gufo` executable. See
`build.log`.

Standalone tool build checks:

```sh
cd /app/gufo/extensions/nemochonk
sh tools/build-forward-probe.sh
sh tools/prefill_forward_check.sh
```

Both completed and produced `build/forward-probe` and
`build/prefill-forward-check`.

## Real-weight MTP test

The standalone test was rebuilt after the final MTP edits:

```sh
ssh rocbox 'cd /app/gufo/extensions/nemochonk && c++ -std=c++23 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I/app/gufo/volumes/gufo-latest/include -I/app/gufo/volumes/gufo-latest -I/opt/rocm/include src/checkpoint.cpp src/reference.cpp src/residency.cpp src/gpu_allocators.cpp src/mtp.cpp tools/mtp_test.cpp /app/gufo/volumes/gufo-latest/build/release/libgufo_safetensors.a /app/gufo/volumes/gufo-latest/build/release/libgufo_json.a /app/gufo/volumes/gufo-latest/build/release/src/platform/os/libgufo_platform.a /app/gufo/volumes/gufo-latest/build/release/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -lpthread -lm -o build/mtp-test'
ssh rocbox 'cd /app/gufo/extensions/nemochonk && timeout 180 ./build/mtp-test /home/slow/files/NemoChonk build --rocm-mib 4096 --cuda-mib 0 --context 32 --depth 3'
```

Result (`mtp-test.log`): loaded 2081 MTP tensors (1791.45 MiB), opened depth 3,
matched depth-3 draft against sequential `Step` outputs, and passed reset,
overwrite/rollback, and token-sensitivity checks with `MTP TEST PASS`.

## Full-model end-to-end MTP server validation

The initial full-model MTP load failed residency with the existing 43,000 MiB
ROCm / 14,848 MiB CUDA budgets:

```text
Error loading model '/home/slow/files/NemoChonk': NemoChonk residency: no complete whole-block placement fits the two weight budgets
```

`plan_probe.cpp` showed that enabling the 1.75 GiB MTP arena requires a
45,000 MiB ROCm budget to keep whole-block placement (44,097.7 MiB ROCm,
13,070.1 MiB CUDA, 10 CUDA suffix blocks). `src/runner.cpp` now selects the
45,000 MiB ROCm budget only for `kMtp`; non-MTP remains 43,000 MiB. See
`build-full-fix.log`.

The rebuilt `gufo` server was started with the requested command on port
18098. Load completed in 460,649 ms:

```text
event=load_completed ... elapsed_ms=460649 ... model=NemoChonk-Nano sessions=1 context_tokens=16384 speculative=mtp draft_limit=3 ...
event=listening ... address=http://127.0.0.1:18098
```

The greedy request in `full-request.json` returned HTTP 200 (`full-response.headers`,
`full-response.json`):

```text
prompt: "The capital of France is"
max_tokens: 16, temperature: 0
text: " Paris. Paris is a city in the north of France. It is the largest"
finish_reason: "length"
usage.draft_tokens: 22
usage.draft_tokens_accepted: 7
timings.draft_rounds: 8
timings.draft_n: 22
timings.draft_n_accepted: 7
```

Server log (`full-server.log`, excerpt in `after-full-server.txt`) confirmed
the same request metrics: `status=200`, `draft_accepted=7`,
`draft_proposed=22`, `draft_rounds=8`, `acceptance_pct=31.8`. No errors
occurred during load or request handling. The server was stopped with
`SIGTERM` at `2026-12-18T05:26:40Z`; port 18098 has no listener and GPU memory
was released.

The profile `/app/gufo/models.ini` `[nemochonk-nano]` was not edited and
remains `speculative = off`; no git commit was made.
