#!/usr/bin/env python3
"""Offline tests for router load-progress propagation and unbuffered SSE proxying."""
import importlib.util
import json
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROUTERS = [Path("/app/gufo/router.py"), Path("/app/llama.cpp/gufo-router.py")]


def load_router(path):
    name = "router_under_test_" + str(abs(hash((str(path), time.time_ns()))))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadyServer(ThreadingHTTPServer):
    daemon_threads = True
    calls = []


class ReadyHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        self.server.calls.append((self.path, time.monotonic()))
        body = json.dumps({"error": {"message": "Loading model", "type": "unavailable_error", "code": "loading"},
                           "progress": 0.05, "message": "Loading weights"}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


class ChunkedServer(ThreadingHTTPServer):
    daemon_threads = True
    first_sent = 0.0
    second_sent = 0.0


class ChunkedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        first = b"data: first\n\n"
        self.wfile.write(f"{len(first):x}\r\n".encode() + first + b"\r\n")
        self.wfile.flush()
        self.server.first_sent = time.monotonic()
        time.sleep(1.0)
        second = b"data: second\n\n"
        self.wfile.write(f"{len(second):x}\r\n".encode() + second + b"\r\n0\r\n\r\n")
        self.wfile.flush()
        self.server.second_sent = time.monotonic()


def event_reader(sock, events, stop_event):
    buffer = b""
    sock.settimeout(0.2)
    while not stop_event.is_set():
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        if not chunk:
            break
        buffer += chunk
        while b"\n\n" in buffer:
            frame, buffer = buffer.split(b"\n\n", 1)
            for line in frame.split(b"\n"):
                if line.startswith(b"data: "):
                    events.append(json.loads(line[6:]))


def test_progress(router_path):
    module = load_router(router_path)
    ready = ReadyServer(("127.0.0.1", 0), ReadyHandler)
    ready.calls = []
    threading.Thread(target=ready.serve_forever, daemon=True).start()
    ready_port = ready.server_address[1]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "model.log"
        log.write_text(
            "load_progress stage=rocm:0 value=0.000000 bytes=0 total_bytes=1000 tensors=0 total_tensors=2\n"
            "load_progress stage=cuda:0 value=0.000000 bytes=0 total_bytes=500 tensors=0 total_tensors=1\n"
        )
        model = "nemochonk-nano"
        module.profiles = {model: (ready_port, log, 131072)}
        module.engines = {model: "gufo"}
        module.states = {model: {"status": "unloaded"}}
        module.metadata = {model: {"context_length": 131072, "architecture": {}, "capabilities": {}}}
        module.stop.clear()
        threading.Thread(target=module.poll, daemon=True).start()
        sse = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
        sse.daemon_threads = True
        threading.Thread(target=sse.serve_forever, daemon=True).start()
        port = sse.server_address[1]
        sock = socket.create_connection(("127.0.0.1", port), timeout=2)
        sock.sendall(b"GET /models/sse HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        events = []
        reader_stop = threading.Event()
        threading.Thread(target=event_reader, args=(sock, events, reader_stop), daemon=True).start()
        steps = [
            ("rocm:0", 0.25, "cuda:0", 0.10, 250, 100, 1, 0),
            ("rocm:0", 0.60, "cuda:0", 0.40, 600, 200, 1, 1),
            ("rocm:0", 0.90, "cuda:0", 0.80, 900, 400, 2, 1),
        ]
        for rs, rv, cs, cv, rb, cb, rt, ct in steps:
            time.sleep(0.32)
            with log.open("a") as f:
                f.write(f"load_progress stage={rs} value={rv:.6f} bytes={rb} total_bytes=1000 tensors={rt} total_tensors=2\n")
                f.write(f"load_progress stage={cs} value={cv:.6f} bytes={cb} total_bytes=500 tensors={ct} total_tensors=1\n")
                f.flush()
        time.sleep(0.45)
        snapshot = module.snapshot()[model]
        assert snapshot["status"] == "loading"
        progress = snapshot["progress"]
        assert set(progress["devices"].keys()) == {"rocm:0", "cuda:0"}, progress
        assert abs(progress["value"] - (900 / 1000 * 1000 + 400) / 1500) < 1e-6, progress
        device_events = []
        for event in events:
            data = event.get("data", {})
            if data.get("status") == "loading" and isinstance(data.get("progress", {}).get("devices"), dict):
                device_events.append(data["progress"])
        assert device_events, events
        last = {"rocm:0": -1.0, "cuda:0": -1.0}
        for prog in device_events:
            assert set(prog["devices"]) == {"rocm:0", "cuda:0"}, prog
            for device, entry in prog["devices"].items():
                assert entry["value"] >= last[device] - 1e-9, (device, last, entry)
                last[device] = entry["value"]
        assert last["rocm:0"] >= 0.9 - 1e-9 and last["cuda:0"] >= 0.8 - 1e-9, last
        assert ready.calls and all(path == "/ready" for path, _ in ready.calls)
        with log.open("a") as f:
            f.write("load_progress stage=load_failed value=0.5 bytes=1000 total_bytes=1500 tensors=3 total_tensors=3\n")
        time.sleep(0.4)
        failed_state = module.snapshot()[model]
        assert failed_state.get("failed") is True, failed_state
        assert failed_state["progress"]["current"] == "load_failed"
        module.stop.set()
        sse.shutdown()
        ready.shutdown()
        reader_stop.set()
        sock.close()
    print(f"PASS progress+SSE {router_path}")


def test_proxy_stream(router_path):
    module = load_router(router_path)
    upstream = ChunkedServer(("127.0.0.1", 0), ChunkedHandler)
    upstream.first_sent = 0.0
    upstream.second_sent = 0.0
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    upstream_port = upstream.server_address[1]
    module.BACKEND = upstream_port
    module.profiles = {}
    module.engines = {}
    module.states = {}
    module.metadata = {}
    module.stop.clear()
    router = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    router.daemon_threads = True
    threading.Thread(target=router.serve_forever, daemon=True).start()
    router_port = router.server_address[1]
    sock = socket.create_connection(("127.0.0.1", router_port), timeout=3)
    start = time.monotonic()
    sock.sendall(b"GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    sock.settimeout(3)
    data = b""
    first_data_time = None
    while True:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            break
        if not chunk:
            break
        if first_data_time is None and b"data: first" in chunk:
            first_data_time = time.monotonic()
        data += chunk
    end_time = time.monotonic()
    assert b"200 OK" in data, data[:200]
    assert b"data: first" in data and b"data: second" in data, data
    assert first_data_time is not None and first_data_time - start < 0.7, (first_data_time - start, end_time - start)
    assert end_time - start >= 0.85, (first_data_time - start, end_time - start)
    assert first_data_time < end_time
    sock.close()
    router.shutdown()
    upstream.shutdown()
    print(f"PASS proxy-stream {router_path} first={first_data_time - start:.3f}s total={end_time - start:.3f}s")


if __name__ == "__main__":
    for router in ROUTERS:
        test_progress(router)
        test_proxy_stream(router)
    print("ALL ROUTER TESTS PASSED")
