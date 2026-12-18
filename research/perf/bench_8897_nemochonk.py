#!/usr/bin/env python3
"""Canonical 8897 three-turn benchmark for native Gufo NemoChonk.

Adapts /home/ubuntu/benchmarks/tools/nemochonk-8897.py: embedded MTP uses
`--speculative mtp` with no --mtp-model; --speculative off uses `off`.
Archives manifest/requests/responses/memory/disk-io/status into runs/<run_id>/,
inserts/updates runs.sqlite3, and invokes tools/ingest-gufo.py.
"""
import argparse
import datetime
import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

ROOT = pathlib.Path("/home/ubuntu/benchmarks")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--speculative", choices=["off", "mtp"], default="off")
    p.add_argument("--model", default="/home/slow/files/NemoChonk")
    p.add_argument("--runtime", default="/app/gufo/gufo-runtime.sh")
    p.add_argument("--repo", default="/app/gufo/volumes/gufo-latest")
    p.add_argument("--port", type=int, default=18097)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--cache-disk", default=None, help="override fresh per-run benchmark cache")
    p.add_argument("--cache-disk-bytes", type=int, default=1073741824)
    p.add_argument("--cache-ram-bytes", type=int, default=1073741824)
    p.add_argument("--load-timeout", type=float, default=900.0)
    p.add_argument("--run-root", default=str(ROOT))
    p.add_argument("--print-command", action="store_true")
    a = p.parse_args()
    root = pathlib.Path(a.run_root)
    rid = "nemochonk-8897-" + a.speculative + "-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    if a.cache_disk is None:
        a.cache_disk = str(pathlib.Path("/home/models/rocbox/cache/gufo-nemochonk-bench") / rid)
    args = [a.runtime, "serve", "llm", "-m", a.model, "-c", str(a.context),
            "-p", str(a.port), "-j", "1", "--served-model-name", "NemoChonk-Nano",
            "--cache-ram-bytes", str(a.cache_ram_bytes), "--cache-disk", a.cache_disk,
            "--cache-disk-bytes", str(a.cache_disk_bytes), "--log-progress",
            "--trace", "<OUT>/trace.jsonl", "--speculative", a.speculative]
    if a.print_command:
        print(json.dumps({"args": args, "speculative": a.speculative, "model": a.model}, indent=2))
        return 0
    w = json.loads((root / "definitions/three-turn-8897.json").read_text())
    prompt = w["initial_prompt"]
    out = root / "runs" / rid
    out.mkdir(parents=True)
    pathlib.Path(a.cache_disk).mkdir(parents=True, exist_ok=True)
    trace = out / "trace.jsonl"
    args = [trace.resolve().as_posix() if x == "<OUT>/trace.jsonl" else x for x in args]
    try:
        revision = subprocess.check_output(["git", "-C", a.repo, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    (out / "manifest.json").write_text(json.dumps({
        "args": args, "command": args, "revision": revision, "workload": w,
        "sampling": "greedy temperature=0 seeds 42/43/44; max_tokens per definition; EOS respected",
        "speculative": a.speculative,
        "environment": {k: v for k, v in os.environ.items() if k.startswith(("GUFO_", "NVME_GPU_DMA_"))},
    }, indent=2))
    db = sqlite3.connect(root / "runs.sqlite3")
    db.execute("INSERT OR REPLACE INTO benchmark_definitions VALUES(?,?,?)",
               ("three-turn-8897", "Three turn EOS respected", json.dumps(w)))
    db.execute("INSERT INTO runs(run_id,engine,model_path,ctx_size,started_at,status,experiment_id,log_path,"
               "ignore_eos,max_generated_tokens,command_line,speculative_type) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
               (rid, "gufo", a.model, a.context, datetime.datetime.now(datetime.timezone.utc).isoformat(), "running",
                "three-turn-8897", str(out / "console.log"), 0, w["max_tokens"], json.dumps(args),
                "mtp" if a.speculative == "mtp" else "none"))
    db.commit()
    print(out, flush=True)
    start = time.monotonic()
    log = (out / "console.log").open("w")
    (out / "clock.json").write_text(json.dumps({"monotonic_origin": start}))
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, GUFO_BENCH_EVENTS=str(out / "events.jsonl"),
                                     GUFO_BENCH_FORWARD=str(out / "forward.jsonl")))
    sampler = subprocess.Popen(["python3", str(root / "tools/sample-memory.py"), str(proc.pid), str(out)])
    status, stage, failure = "failed", "loading", None
    finished = threading.Event()

    def state(value, stage_value, error=None):
        tmp = out / "status.tmp"
        tmp.write_text(json.dumps(dict(status=value, stage=stage_value, error=error, server_exit_code=proc.poll())))
        tmp.replace(out / "status.json")

    def heartbeat():
        previous = None
        with (out / "disk-io.jsonl").open("a", buffering=1) as io:
            while not finished.is_set():
                try:
                    values = dict(line.split(":", 1) for line in pathlib.Path(f"/proc/{proc.pid}/io").read_text().splitlines())
                    now = time.monotonic_ns() // 1000
                    read = int(values["read_bytes"])
                    if previous is not None:
                        io.write(json.dumps(dict(start_us=previous[0], end_us=now, bytes=max(0, read - previous[1]))) + "\n")
                    previous = (now, read)
                except (OSError, ValueError, KeyError):
                    pass
                if finished.wait(1):
                    break
                state("active", stage)

    state("active", stage)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()

    def req(prompt_text, n, seed, turn):
        nonlocal stage
        stage = f"turn-{turn}"
        body = dict(prompt=prompt_text, max_tokens=n, seed=seed, stream=False, cache_prompt=True)
        with (out / "requests.jsonl").open("a") as f:
            f.write(json.dumps(dict(turn=turn, monotonic_s=time.monotonic(), body=body)) + "\n")
        t = time.monotonic()
        r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=3600) as f:
            result = json.load(f)
        with (out / "responses.jsonl").open("a") as f:
            f.write(json.dumps(dict(turn=turn, monotonic_s=time.monotonic(), elapsed=time.monotonic() - t, response=result)) + "\n")
        print(turn, result.get("usage"), flush=True)
        return result["choices"][0]["text"]

    try:
        deadline = time.monotonic() + a.load_timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as f:
                    if f.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("startup timeout")
            time.sleep(1)
        req(w["warmup"], w["warmup_max_tokens"], 42, 0)
        history = prompt
        for i in range(3):
            output = req(history, w["max_tokens"], w["seeds"][i], i + 1)
            if i < 2:
                history += "\nAssistant: " + output + "\nUser: " + w["followups"][i] + "\nAssistant:"
        status = "completed"
    except Exception as e:
        failure = str(e)
        try:
            lines = (out / "console.log").read_text(errors="replace").splitlines()
            failure = next((line[-1000:] for line in reversed(lines) if "Error loading model" in line or "GGML_ASSERT" in line), failure)
        except OSError:
            pass
        traceback.print_exc()
    finally:
        finished.set()
        thread.join()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        sampler.terminate()
        sampler.wait()
        log.close()
        if status == "completed":
            (out / "completion.json").write_text(json.dumps({"timings": {}, "completed": True}))
        try:
            os.link(out / "console.log", out / "server.log")
        except OSError:
            (out / "server.log").write_text((out / "console.log").read_text())
        state("complete" if status == "completed" else "failed", stage, failure)
        db.execute("UPDATE runs SET status=?,exit_code=?,ended_at=? WHERE run_id=?",
                   (status, proc.returncode, datetime.datetime.now(datetime.timezone.utc).isoformat(), rid))
        db.commit()
    subprocess.run(["python3", str(root / "tools/ingest-gufo.py"), rid], check=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
