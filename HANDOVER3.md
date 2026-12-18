# Launching Gufo and the benchmark dashboard

## Original independent Gufo setup

Gufo was independently launchable on rocbox before being used behind the later llama:8080 mixed-engine setup. Do not assume llama:8080 is the original Gufo endpoint or a prerequisite for developing NemoChonk.

- Gufo router public API: `http://rocbox:18184/v1`.
- Its private llama-swap backend: `127.0.0.1:18185` inside rocbox.
- Loading/status SSE: `http://rocbox:18184/models/sse`.
- Benchmark-only server in existing 8897 harnesses: port 18097.
- ANGEL runtime benchmark dashboard: `http://rocbox:8787/` (monitor:8787 may be an alternative network alias; verify it).

The router is `/app/gufo/router.py`, reads `/app/gufo/models.ini` by default, and launches native Gufo via `/app/gufo/gufo-runtime.sh`. It owns its llama-swap child and shuts it down on termination. Do not launch a second llama-swap manually for the same router.

## Launch commands

From rocbox-terminal, validate the configuration without loading weights:

```sh
ssh rocbox 'cd /app/gufo && python3 router.py --validate'
```

Launch the independent router in the foreground (use a managed background shell job or existing supervisor for persistent operation):

```sh
ssh rocbox 'cd /app/gufo && python3 -u router.py'
```

Defaults are 18184/18185. Explicit equivalent:

```sh
ssh rocbox 'cd /app/gufo && GUFO_ROUTER_PORT=18184 GUFO_ROUTER_BACKEND_PORT=18185 python3 -u router.py'
```

For an alternate instance, use distinct public/backend ports AND GUFO_ROUTER_STATE to avoid sharing generated configuration/logs. Do not run competing full-residency model loads. Use existing GPU lease/eviction controls and coordinate with the user.

List models and observe loading:

```sh
curl -fsS http://rocbox:18184/v1/models
curl -N http://rocbox:18184/models/sse
```

Use the served-model-name from the INI/API when submitting OpenAI-compatible requests. Listing models should not unload or load weights.

Native CLI without the router:

```sh
ssh rocbox '/app/gufo/gufo-runtime.sh --help'
ssh rocbox '/app/gufo/gufo-runtime.sh serve llm --help'
```

The runtime wrapper sets ROCm/CUDA library paths and executes the MAIN release binary `/app/gufo/volumes/gufo-latest/build/release/gufo`. Use actual profile arguments when launching a native benchmark server. Keep the main binary and models.ini current as required in HANDOVER2.md.

## Restore the convenient gufo command

The desktop `~/.local/bin/gufo` forwards to rocbox's `~/.local/bin/gufo`. The latter uses no arguments to start/reuse an s6-supervised router and arguments to run the native CLI. Its state directory is `~/.local/state/gufo-router` with `run`, `server.log`, `supervisor.log`.

Observed blocker: the rocbox wrapper sets root=$HOME/gufo and the s6 run script invokes /home/ubuntu/gufo/router.py, but those runtime files are now under /app/gufo. Correct the wrapper root and supervisor run script to /app/gufo when restoring this workflow; preserve their existing lifecycle behavior. Check supervisor status before starting or restarting. Do not blindly start another instance. Once repaired, the user should again be able to type `gufo` on rocbox-terminal and use 18184, or `gufo <native CLI arguments>`. No separate gufo-router executable was found on rocbox PATH; the actual router entry point is router.py.

## Benchmark dashboard

Existing read-only ANGEL dashboard source: `/app/llama.cpp/research/angel/dashboard/server.py`. It is engine-independent for compatible capture artifacts, despite living in the llama.cpp tree. It uses standard-library Python, no GPU allocation. Launch inside rocbox:

```sh
ssh rocbox 'python3 -B /app/llama.cpp/research/angel/dashboard/server.py --root /home/models/rocbox --extra-root /home/ubuntu/benchmarks/runs --port 8787'
```

Use a managed background job for persistent operation. Open `http://rocbox:8787/` on the trusted network. Health: `/health`; capture index: `/api/runs`; individual capture: `/api/run?name=<run-directory-name>`; evaluation UI: `/eval`. The dashboard scans direct child directories for `manifest.json` and `server.log`; preserve compatible instrumentation and capture structure. The extra-root option is supported by current source. The canonical runs directory is currently missing, so recreate it when starting new benchmark captures; retain the existing SQLite archive and historical captures under /home/models/rocbox. The dashboard is not itself a benchmark runner or a replacement for the SQLite archive.

For 8897 workload details, scripts, telemetry and recording rules see HANDOVER2.md. Ensure each new benchmark appears in the dashboard and archive, with actual timings and exact configuration. Do not expose the unauthenticated router/dashboard publicly; use the trusted network or authenticated access.

## Verification status

Inspected actual router, runtime wrapper, s6 launcher, dashboard source and historical logs on 2026-12-18. No listeners on 18184, 18185, 8080 or 8787 were present inside rocbox at inspection time. Commands above are based on source and documented arguments, not a fresh successful launch. No service was started or repaired while writing this file.
