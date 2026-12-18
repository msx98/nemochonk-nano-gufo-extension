#!/usr/bin/env python3
"""NemoChonk cold-cache prefill/decode/MTP comparison harness (runs on rocbox).

Writes machine-readable results.json + summary.md and per-mode server logs,
memory samples and trace. Does not modify benchmark definitions or models.ini.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path("/home/ubuntu/benchmarks")


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")


def iso_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_text(path):
    try:
        return pathlib.Path(path).read_text(errors="replace")
    except OSError:
        return ""


def proc_io(pid):
    out = {}
    for line in read_text(f"/proc/{pid}/io").splitlines():
        parts = line.replace(":", " ").split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def proc_status(pid):
    out = {}
    for line in read_text(f"/proc/{pid}/status").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k in ("VmRSS", "VmSwap", "VmHWM", "VmPeak", "Threads"):
                out[k] = v.strip()
    return out


def gpu_snapshot():
    snap = {"mono_s": time.monotonic(), "utc": iso_now(), "amd_sysfs": {}, "cuda": {}, "rocm_smi": None}
    for p in sorted(pathlib.Path("/sys/class/drm").glob("card*/device/mem_info_*")):
        try:
            snap["amd_sysfs"][str(p)] = int(p.read_text())
        except (OSError, ValueError):
            pass
    try:
        snap["cuda"]["gpus"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=3).strip()
        snap["cuda"]["compute_apps"] = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        snap["cuda"]["error"] = str(exc)
    try:
        snap["rocm_smi"] = json.loads(subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"], text=True, timeout=3))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        snap["rocm_smi_error"] = str(exc)
    return snap


class MemorySampler(threading.Thread):
    def __init__(self, pid, path):
        super().__init__(daemon=True)
        self.pid = pid
        self.path = path
        self.stop_event = threading.Event()

    def run(self):
        with open(self.path, "a", buffering=1) as log:
            while not self.stop_event.is_set():
                row = {"mono_us": time.monotonic_ns() // 1000, "utc": iso_now()}
                try:
                    row["status"] = proc_status(self.pid)
                    row["io"] = proc_io(self.pid)
                except RuntimeError:
                    row["status"] = {}
                mem = {}
                for line in read_text("/proc/meminfo").splitlines():
                    k, _, v = line.partition(":")
                    if k in ("MemAvailable", "MemFree", "SwapFree", "SwapTotal", "Dirty", "Writeback"):
                        mem[k] = v.strip()
                row["meminfo"] = mem
                amd = {}
                for p in pathlib.Path("/sys/class/drm").glob("card*/device/mem_info_*"):
                    try:
                        amd[str(p)] = int(p.read_text())
                    except (OSError, ValueError):
                        pass
                row["amd_sysfs"] = amd
                try:
                    row["cuda"] = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                        text=True, timeout=2).strip()
                except (OSError, subprocess.SubprocessError):
                    row["cuda"] = None
                log.write(json.dumps(row) + "\n")
                self.stop_event.wait(1.0)


def token_count(tokenizer_test, tekken, text, tmp):
    tmp.write_text(text)
    out = subprocess.check_output([tokenizer_test, tekken, "@" + str(tmp)], text=True, timeout=60)
    m = re.search(r"tokens=(\d+)", out)
    if not m:
        raise RuntimeError(f"tokenizer-test did not report token count: {out!r}")
    return int(m.group(1))


def make_exact_prompt(target, tokenizer_test, tekken, tmp, cache):
    base = "Virtual memory maps pages to physical frames using page tables. "
    filler = base * (max(8, target // 2 + 8))

    def count(n):
        key = (target, n)
        if key not in cache:
            cache[key] = token_count(tokenizer_test, tekken, filler[:n], tmp)
        return cache[key]

    lo, hi, best = 0, len(filler), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if count(mid) <= target:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    if count(best) == target:
        return filler[:best]
    for n in range(max(0, best - 3), min(len(filler), best + 8)):
        if count(n) == target:
            return filler[:n]
    raise RuntimeError(f"could not calibrate exact {target}-token prompt (nearest {count(best)} at {best} chars)")


def http_json(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read())


def wait_ready(base, proc, log_path, timeout_s):
    start = time.monotonic()
    next_report = 30.0
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}; tail:\n{read_text(log_path)[-4000:]}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return time.monotonic() - start
        except (OSError, urllib.error.URLError):
            pass
        elapsed = time.monotonic() - start
        if elapsed > timeout_s:
            raise RuntimeError(f"server not ready after {elapsed:.1f}s; tail:\n{read_text(log_path)[-4000:]}")
        if elapsed >= next_report:
            print(f"[wait] {base} loading elapsed={elapsed:.0f}s", flush=True)
            next_report += 30.0
        time.sleep(1.0)


def derive(rec):
    t = rec.get("timings") or {}
    u = rec.get("usage") or {}
    prompt_n = t.get("prompt_n", u.get("prompt_tokens", 0))
    prompt_ms = t.get("prompt_ms", 0.0)
    pred_n = t.get("predicted_n", u.get("completion_tokens", 0))
    pred_ms = t.get("predicted_ms", 0.0)
    rec["derived"] = {
        "prefill_tok_s": (prompt_n * 1000.0 / prompt_ms) if prompt_ms else (t.get("prompt_per_second") or u.get("prompt_tokens_per_second")),
        "decode_tok_s": (pred_n * 1000.0 / pred_ms) if pred_ms else (t.get("predicted_per_second") or u.get("completion_tokens_per_second")),
        "prompt_tokens_per_second_reported": u.get("prompt_tokens_per_second"),
        "completion_tokens_per_second_reported": u.get("completion_tokens_per_second"),
        "cache_n": t.get("cache_n", u.get("cached_tokens")),
        "generated": pred_n,
        "draft_n": t.get("draft_n", u.get("draft_tokens", 0)),
        "draft_accepted": t.get("draft_n_accepted", u.get("draft_tokens_accepted", 0)),
        "draft_rounds": t.get("draft_rounds", 0),
    }
    return rec


def parse_residency(log_text):
    m = re.search(r"NemoChonk residency: allocated ROCm=([\d.]+) MiB CUDA=([\d.]+) MiB tensors=(\d+)", log_text)
    if not m:
        return None
    return {"rocm_mib": float(m.group(1)), "cuda_mib": float(m.group(2)), "tensors": int(m.group(3))}


class Server:
    def __init__(self, args, spec, outdir, port, model, ctx):
        self.a = args
        self.spec = spec
        self.outdir = outdir
        self.port = port
        self.model = model
        self.ctx = ctx
        self.base = f"http://127.0.0.1:{port}"
        self.log_path = outdir / f"server-{spec}.log"
        self.trace_path = outdir / f"trace-{spec}.jsonl"
        self.cache_dir = pathlib.Path(args.cache_root) / outdir.name / spec
        self.mem_path = outdir / f"memory-{spec}.jsonl"
        self.proc = None
        self.sampler = None
        self.log = None
        self.argv = None

    def build_argv(self):
        runtime = self.a.runtime if self.a.runtime and pathlib.Path(self.a.runtime).exists() else self.a.binary
        argv = [runtime, "serve", "llm", "-m", self.model, "-c", str(self.ctx),
                "-p", str(self.port), "-j", "1", "--served-model-name", "NemoChonk-Nano",
                "--cache-ram-bytes", "off", "--cache-disk-bytes", str(self.a.disk_cache_bytes),
                "--log-progress", "--trace", str(self.trace_path),
                "--speculative", self.spec]
        if self.a.disk_cache_bytes:
            argv += ["--cache-disk", str(self.cache_dir)]
        return argv

    def start(self):
        self.argv = self.build_argv()
        if self.a.disk_cache_bytes:
            self.cache_dir.mkdir(parents=True, exist_ok=False)
        self.log = open(self.log_path, "w")
        live_log = self.outdir / "server.log"
        live_log.unlink(missing_ok=True)
        live_log.symlink_to(self.log_path.name)
        print(f"[launch] spec={self.spec} argv={self.argv}", flush=True)
        self.proc = subprocess.Popen(self.argv, stdout=self.log, stderr=subprocess.STDOUT)
        self.sampler = MemorySampler(self.proc.pid, self.mem_path)
        self.sampler.start()
        load_s = wait_ready(self.base, self.proc, self.log_path, self.a.load_timeout)
        time.sleep(5.0)
        return load_s

    def stop(self):
        if self.sampler:
            self.sampler.stop_event.set()
            self.sampler.join(timeout=5)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log:
            self.log.close()

    def residency(self):
        return parse_residency(read_text(self.log_path))

    def checkpoint_maps_count(self):
        maps = read_text(f"/proc/{self.proc.pid}/maps")
        return sum(1 for line in maps.splitlines() if "NemoChonk" in line or str(self.model) in line)


def run_request(server, body, timeout, store):
    before_io = proc_io(server.proc.pid)
    before_stat = read_text(f"/proc/{server.proc.pid}/stat")
    t0 = time.monotonic()
    status, data = http_json(server.base + "/v1/completions", body, timeout)
    wall = time.monotonic() - t0
    after_io = proc_io(server.proc.pid)
    rec = {
        "turn": store["next_turn"], "monotonic_s": t0, "elapsed_s": wall, "http_status": status,
        "body": {k: v for k, v in body.items() if k != "prompt"},
        "prompt_sha256": hashlib.sha256(body["prompt"].encode()).hexdigest(),
        "prompt_chars": len(body["prompt"]),
        "response": data,
        "usage": data.get("usage", {}), "timings": data.get("timings", {}),
        "output_text": (data.get("choices") or [{}])[0].get("text", ""),
        "io_before": before_io, "io_after": after_io,
        "disk_io_delta": {
            "rchar": after_io.get("rchar", 0) - before_io.get("rchar", 0),
            "read_bytes": after_io.get("read_bytes", 0) - before_io.get("read_bytes", 0),
        },
    }
    store["next_turn"] += 1
    store["requests"].append({"turn": rec["turn"], "monotonic_s": t0, "body": body})
    store["responses"].append({"turn": rec["turn"], "monotonic_s": time.monotonic(),
                               "elapsed": wall, "response": data})
    derive(rec)
    return rec


def verify_disk_cache(server, prompt, timeout, store):
    """Require a real disk-tier restore; a live or RAM hit is not sufficient."""
    body = {"model": "NemoChonk-Nano", "prompt": "Disk persistence verification. " + prompt,
            "max_tokens": 8, "temperature": 0, "seed": 42, "stream": False,
            "cache_prompt": True, "cache_persist": True}
    result = {"ok": False, "path": str(server.cache_dir)}
    try:
        result["capture"] = run_request(server, body, timeout, store)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if server.proc.poll() is not None:
                raise RuntimeError("server exited while waiting for disk publication")
            published = re.search(r"event=published .*payload_bytes=(\d+)", read_text(server.log_path))
            if published:
                result["published_bytes"] = int(published.group(1))
                break
            time.sleep(1)
        if not result.get("published_bytes"):
            raise RuntimeError("no nonempty disk cache publication observed")
        other = dict(body, prompt="An entirely unrelated question: what is a triangle?",
                     max_tokens=1, cache_prompt=False, cache_persist=False)
        result["displace"] = run_request(server, other, timeout, store)
        result["restore"] = run_request(server, body, timeout, store)
        restore = result["restore"]
        component = restore["timings"].get("component_cache") or {}
        result["reuse"] = component.get("reuse")
        result["cached_tokens"] = restore["derived"]["cache_n"]
        result["output_match"] = restore["output_text"] == result["capture"]["output_text"]
        result["ok"] = (result["reuse"] == "disk" and (result["cached_tokens"] or 0) > 0
                        and result["output_match"])
        if not result["ok"]:
            result["error"] = "expected a nonempty disk restore and matching greedy output"
    except Exception as exc:
        result["error"] = str(exc)
    print(f"[{server.spec}] disk cache check: { {k: v for k, v in result.items() if k not in ('capture', 'displace', 'restore')} }",
          flush=True)
    return result


def register_archive(outdir, a, run_id):
    db = sqlite3.connect(ROOT / "runs.sqlite3")
    argv = [a.runtime if pathlib.Path(a.runtime).exists() else a.binary, "serve", "llm", "-m", a.model]
    try:
        rev = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        rev = None
    manifest = {
        "run_id": run_id, "kind": "nemochonk-perf-matrix", "args": argv, "revision": rev,
        "started_at": iso_now(), "model": a.model,
        "environment": {k: v for k, v in os.environ.items() if k.startswith(("GUFO_", "NEMOCHONK_"))},
        "disk_cache_bytes": a.disk_cache_bytes,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (outdir / "clock.json").write_text(json.dumps({"monotonic_origin": time.monotonic()}))
    try:
        db.execute(
            "INSERT OR REPLACE INTO runs(run_id,engine,model_path,ctx_size,started_at,status,experiment_id,"
            "log_path,ignore_eos,max_generated_tokens,command_line) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, "gufo", a.model, a.context, iso_now(), "running", "nemochonk-perf-matrix",
             str(outdir / "server.log"), 0, a.decode_tokens, json.dumps(argv)))
        db.commit()
    except sqlite3.Error as exc:
        print(f"[archive] sqlite insert warning: {exc}", flush=True)
    return db


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", default="/app/gufo/volumes/gufo-latest/build/release/gufo")
    p.add_argument("--runtime", default="/app/gufo/gufo-runtime.sh",
                   help="wrapper used if it exists, else --binary")
    p.add_argument("--repo", default="/app/gufo/extensions/nemochonk")
    p.add_argument("--model", default="/home/slow/files/NemoChonk")
    p.add_argument("--tokenizer-test", default="/app/gufo/extensions/nemochonk/build/tokenizer-test")
    p.add_argument("--tekken", default="")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--port", type=int, default=18097)
    p.add_argument("--spec", choices=["off", "mtp", "both"], default="both")
    p.add_argument("--pp-sizes", default="64,512,2048,8192")
    p.add_argument("--pp-reps", type=int, default=3)
    p.add_argument("--decode-reps", type=int, default=2)
    p.add_argument("--decode-tokens", type=int, default=192)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--load-timeout", type=float, default=900.0)
    p.add_argument("--results-dir", default=str(ROOT / "perf-runs"))
    p.add_argument("--out-root", default=str(ROOT / "runs"))
    p.add_argument("--cache-root", default="/home/models/rocbox/cache/gufo-nemochonk-bench")
    p.add_argument("--disk-cache-bytes", type=int, default=1 << 30)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.disk_cache_bytes < 0:
        p.error("--disk-cache-bytes must be nonnegative")
    specs = ["off", "mtp"] if a.spec == "both" else [a.spec]
    pp_sizes = [int(x) for x in a.pp_sizes.split(",") if x.strip()]
    tekken = a.tekken or str(pathlib.Path(a.model) / "tekken.json")
    run_id = "nemochonk-perf-" + utc()
    outdir = (pathlib.Path(a.out_root) if a.archive else pathlib.Path(a.results_dir)) / run_id
    if a.dry_run:
        print(json.dumps({
            "run_id": run_id, "outdir": str(outdir), "specs": specs, "pp_sizes": pp_sizes,
            "decode_tokens": a.decode_tokens, "load_timeout_s": a.load_timeout,
            "model": a.model, "binary": a.binary, "runtime": a.runtime,
            "server_argv": {spec: Server(a, spec, outdir, a.port, a.model, a.context).build_argv() for spec in specs},
            "disk_cache_check": bool(a.disk_cache_bytes),
            "note": "dry run: no tokenizer calibration, no server launched",
        }, indent=2))
        return 0
    if not pathlib.Path(a.tokenizer_test).exists():
        raise SystemExit(f"tokenizer-test missing at {a.tokenizer_test}; build tools/tokenizer_test or pass --tokenizer-test")
    outdir.mkdir(parents=True, exist_ok=True)
    prompt_dir = outdir / "prompts"
    prompt_dir.mkdir(exist_ok=True)
    tmp = prompt_dir / ".tmp.txt"
    cache = {}
    prompts = {}
    for n in pp_sizes:
        prompts[n] = make_exact_prompt(n, a.tokenizer_test, tekken, tmp, cache)
        (prompt_dir / f"pp{n}.txt").write_text(prompts[n])
    tmp.unlink(missing_ok=True)
    store = {"next_turn": 0, "requests": [], "responses": []}
    start_mono = time.monotonic()
    db = register_archive(outdir, a, run_id) if a.archive else None
    (outdir / "clock.json").write_text(json.dumps({"monotonic_origin": start_mono}))
    all_results = {"meta": {
        "run_id": run_id, "started_at": iso_now(), "model": a.model, "binary": a.binary,
        "runtime": a.runtime, "git_revision": None, "pp_sizes": pp_sizes,
        "decode_tokens": a.decode_tokens, "pp_reps": a.pp_reps, "decode_reps": a.decode_reps,
        "sampling": {"temperature": 0, "seed": 42, "cache_prompt": False},
        "cache_flags": ["--cache-ram-bytes off", f"--cache-disk-bytes {a.disk_cache_bytes}"],
        "prefill_batch": os.environ.get("NEMOCHONK_PREFILL_BATCH", "default"),
        "gpu_start": gpu_snapshot(),
    }, "modes": {}}
    try:
        all_results["meta"]["git_revision"] = subprocess.check_output(
            ["git", "-C", a.repo, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    status = "failed"
    try:
        for spec in specs:
            srv = Server(a, spec, outdir, a.port, a.model, a.context)
            logs_offset = 0
            mode = {"spec": spec, "argv": srv.build_argv(), "started_at": iso_now(), "cases": {}}
            try:
                mode["load_s"] = srv.start()
                mode["residency"] = srv.residency()
                mode["checkpoint_maps_after_load"] = srv.checkpoint_maps_count()
                mode["gpu_after_load"] = gpu_snapshot()
                mode["cases"]["prefill"] = {}
                for n in pp_sizes:
                    reps = []
                    repeats = max(1, a.pp_reps // 2) if n >= 8192 else a.pp_reps
                    for _ in range(repeats):
                        body = {"model": "NemoChonk-Nano", "prompt": prompts[n], "max_tokens": 1,
                                "temperature": 0, "seed": 42, "stream": False, "cache_prompt": False}
                        rec = run_request(srv, body, a.timeout, store)
                        print(f"[{spec}] prefill={n} prompt_n={rec['timings'].get('prompt_n')} "
                              f"tok_s={rec['derived']['prefill_tok_s']} cache={rec['derived']['cache_n']}", flush=True)
                        reps.append(rec)
                    mode["cases"]["prefill"][str(n)] = reps
                decode_recs = []
                for _ in range(a.decode_reps):
                    body = {"model": "NemoChonk-Nano", "prompt": prompts[pp_sizes[0]], "max_tokens": a.decode_tokens,
                            "temperature": 0, "seed": 42, "stream": False, "cache_prompt": False}
                    rec = run_request(srv, body, a.timeout, store)
                    print(f"[{spec}] decode generated={rec['derived']['generated']} "
                          f"tok_s={rec['derived']['decode_tok_s']} drafts={rec['derived']['draft_n']} "
                          f"accepted={rec['derived']['draft_accepted']}", flush=True)
                    decode_recs.append(rec)
                mode["cases"]["decode"] = decode_recs
                if a.disk_cache_bytes:
                    cache_prompt = prompts[min(pp_sizes, key=lambda n: abs(n - 2048))]
                    mode["cache_check"] = verify_disk_cache(srv, cache_prompt, a.timeout, store)
                mode["gpu_after_requests"] = gpu_snapshot()
                mode["finished_at"] = iso_now()
            except Exception as exc:
                mode["error"] = str(exc)
                mode["console_tail"] = read_text(srv.log_path)[-8000:]
                raise
            finally:
                srv.stop()
                all_results["modes"][spec] = mode
    finally:
        all_results["finished_at"] = iso_now()
        mode_ok = all("error" not in m and (not a.disk_cache_bytes or m.get("cache_check", {}).get("ok"))
                      for m in all_results["modes"].values())
        status = "completed" if mode_ok and len(all_results["modes"]) == len(specs) else "failed"
        (outdir / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in store["requests"]))
        (outdir / "responses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in store["responses"]))
        # Combine logs into dashboard-compatible server.log
        parts = []
        for spec in specs:
            pth = outdir / f"server-{spec}.log"
            if pth.exists():
                parts.append(f"=== server-{spec}.log ===\n" + read_text(pth))
        (outdir / "server.log").unlink(missing_ok=True)
        (outdir / "server.log").write_text("".join(parts))
        (outdir / "status.json").write_text(json.dumps({"status": status, "run_id": run_id}))
        # Derived checks
        checks = {}
        off = all_results["modes"].get("off")
        mtp = all_results["modes"].get("mtp")
        if off and mtp and off.get("cases", {}).get("decode") and mtp.get("cases", {}).get("decode"):
            off_dec = off["cases"]["decode"][0]
            mtp_dec = mtp["cases"]["decode"][0]
            checks["mtp_output_match"] = off_dec.get("output_text") == mtp_dec.get("output_text")
            if off_dec["derived"]["decode_tok_s"] and mtp_dec["derived"]["decode_tok_s"]:
                checks["mtp_decode_speedup"] = mtp_dec["derived"]["decode_tok_s"] / off_dec["derived"]["decode_tok_s"]
        for spec, mode in all_results["modes"].items():
            if "cases" not in mode:
                continue
            for n, reps in mode.get("cases", {}).get("prefill", {}).items():
                vals = [r["derived"]["prefill_tok_s"] for r in reps if r["derived"]["prefill_tok_s"]]
                if vals:
                    checks[f"{spec}_pp{n}_tok_s_median"] = statistics.median(vals)
                    checks[f"{spec}_pp{n}_cache_n_max"] = max((r["derived"]["cache_n"] or 0) for r in reps)
            if "cache_check" in mode:
                checks[f"{spec}_disk_cache_ok"] = mode["cache_check"]["ok"]
                checks[f"{spec}_disk_cache_reuse"] = mode["cache_check"].get("reuse")
                checks[f"{spec}_disk_cache_tokens"] = mode["cache_check"].get("cached_tokens")
                checks[f"{spec}_disk_cache_output_match"] = mode["cache_check"].get("output_match")
            dec = mode.get("cases", {}).get("decode", [])
            if not dec:
                continue
            vals = [r["derived"]["decode_tok_s"] for r in dec if r["derived"]["decode_tok_s"]]
            if vals:
                checks[f"{spec}_decode_tok_s_median"] = statistics.median(vals)
            checks[f"{spec}_decode_min_generated"] = min(r["derived"]["generated"] for r in dec)
            checks[f"{spec}_decode_ge_128"] = all(r["derived"]["generated"] >= 128 for r in dec)
            checks[f"{spec}_disk_rchar_max_delta"] = max(
                r["disk_io_delta"]["rchar"] for r in mode["cases"]["decode"]
                + [r for reps in mode["cases"]["prefill"].values() for r in reps])
        checks["target_pp2048_ge_100"] = checks.get("off_pp2048_tok_s_median", 0) >= 100
        checks["target_pp2048_ge_200"] = checks.get("off_pp2048_tok_s_median", 0) >= 200
        checks["target_tg_ge_10"] = checks.get("off_decode_tok_s_median", 0) >= 10
        checks["target_tg_ge_15"] = checks.get("off_decode_tok_s_median", 0) >= 15
        all_results["checks"] = checks
        (outdir / "results.json").write_text(json.dumps(all_results, indent=2))
        # Markdown table
        lines = ["# NemoChonk perf results", "", f"run_id: `{run_id}`", f"revision: `{all_results['meta'].get('git_revision')}`",
                 f"model: `{a.model}`", f"sampling: temperature=0 seed=42 cache_prompt=false; cache flags `{all_results['meta']['cache_flags']}`", "",
                 "| Mode | Case | Prompt tokens | Cached | Prefill tok/s | Decode tok/s | Generated | Drafts proposed/accepted | Disk rchar delta | Status |",
                 "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
        for spec in specs:
            mode = all_results["modes"].get(spec, {})
            if "error" in mode or not mode.get("cases", {}).get("decode"):
                lines.append(f"| {spec} | load/run | - | - | - | - | - | - | - | ERROR: {mode.get('error','missing')} |")
                continue
            for n in pp_sizes:
                reps = mode["cases"]["prefill"][str(n)]
                vals = [r["derived"]["prefill_tok_s"] for r in reps if r["derived"]["prefill_tok_s"]]
                med = statistics.median(vals) if vals else 0
                pn = reps[0]["timings"].get("prompt_n")
                cache = max((r["derived"]["cache_n"] or 0) for r in reps)
                dr = max(r["disk_io_delta"]["rchar"] for r in reps)
                lines.append(f"| {spec} | prefill PP{n} | {pn} | {cache} | {med:.2f} | - | - | - | {dr} | ok={len(vals)==len(reps)} |")
            dec = mode["cases"]["decode"]
            vals = [r["derived"]["decode_tok_s"] for r in dec if r["derived"]["decode_tok_s"]]
            med = statistics.median(vals) if vals else 0
            r0 = dec[0]["derived"]
            dr = max(r["disk_io_delta"]["rchar"] for r in dec)
            lines.append(f"| {spec} | decode | {dec[0]['timings'].get('prompt_n')} | {r0['cache_n']} | - | {med:.2f} | {r0['generated']} | {r0['draft_n']}/{r0['draft_accepted']} | {dr} | generated_ge_128={r0['generated'] >= 128} mtp_match={checks.get('mtp_output_match')} |")
        lines += ["", "## Checks", "```json", json.dumps(checks, indent=2), "```", ""]
        lines += ["Residency: ```json", json.dumps({s: m.get("residency") for s, m in all_results["modes"].items()}, indent=2), "```", ""]
        (outdir / "summary.md").write_text("\n".join(lines) + "\n")
        (outdir / "completion.json").write_text(json.dumps({"completed": status == "completed", "checks": checks}))
        if db is not None:
            try:
                db.execute("UPDATE runs SET status=?, ended_at=? WHERE run_id=?",
                           (status, iso_now(), run_id))
                db.commit()
            except sqlite3.Error as exc:
                print(f"[archive] sqlite update warning: {exc}", flush=True)
            ingest = ROOT / "tools" / "ingest-gufo.py"
            if ingest.exists():
                rc = subprocess.run(["python3", str(ingest), run_id]).returncode
                print(f"[archive] ingest rc={rc} run_id={run_id}", flush=True)
        print(f"[done] status={status} outdir={outdir} summary={outdir / 'summary.md'}", flush=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
