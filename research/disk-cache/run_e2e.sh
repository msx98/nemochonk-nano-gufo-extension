#!/bin/bash
set -euo pipefail
DIR=/app/gufo/extensions/nemochonk/research/disk-cache
CACHE=/home/models/rocbox/cache/gufo-nemochonk
export GUFO_MODEL=nemochonk-nano
export GUFO_BIN=/app/gufo/gufo-runtime.sh
export MODELS_INI=/app/gufo/models.ini
export GUFO_ROUTER_HOST=127.0.0.1
export GUFO_ROUTER_PORT=18097
mkdir -p "$DIR" "$CACHE"
rm -f "$DIR"/server1.log "$DIR"/server2.log "$DIR"/request1.json "$DIR"/request2.json "$DIR"/request3.json "$DIR"/pid "$DIR"/summary.txt
find "$CACHE" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
start_server() {
  echo "starting server log=$1 at $(date -Is)" >> "$DIR/summary.txt"
  /usr/bin/python3 /app/gufo/launch.py > "$1" 2>&1 &
  echo $! > "$DIR/pid"
}
stop_server() {
  local pid
  pid=$(cat "$DIR/pid")
  echo "stopping pid=$pid at $(date -Is)" >> "$DIR/summary.txt"
  kill -TERM "$pid" 2>/dev/null || true
  for i in $(seq 1 120); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL "$pid" 2>/dev/null || true
}
wait_ready() {
  local log=$1 pid
  pid=$(cat "$DIR/pid")
  for i in $(seq 1 1200); do
    if curl -fsS --max-time 2 http://127.0.0.1:18097/ready >/dev/null 2>&1; then
      echo "ready at $(date -Is) elapsed_s=$i" >> "$DIR/summary.txt"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "server exited early; tail:" >> "$DIR/summary.txt"
      tail -80 "$log" >> "$DIR/summary.txt"
      return 1
    fi
    sleep 1
  done
  echo "ready timeout" >> "$DIR/summary.txt"
  tail -80 "$log" >> "$DIR/summary.txt"
  return 1
}
do_request() {
  local out=$1
  local prompt_file=${2:-$DIR/prompt.txt}
  local start
  start=$(date +%s)
  echo "request start $(date -Is) out=$out prompt=$prompt_file" >> "$DIR/summary.txt"
  python3 - "$prompt_file" "$out" <<"PY"
import json, sys, urllib.request
prompt = open(sys.argv[1], encoding="utf-8").read()
body = json.dumps({"model": "NemoChonk-Nano", "prompt": prompt, "max_tokens": 2, "temperature": 0}).encode()
req = urllib.request.Request("http://127.0.0.1:18097/v1/completions", data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = resp.read()
        open(sys.argv[2], "wb").write(data)
        print("STATUS", resp.status, data[:400].decode("utf-8", "replace"))
except urllib.error.HTTPError as e:
    data = e.read()
    open(sys.argv[2], "wb").write(data)
    print("HTTPS", e.code, data[:800].decode("utf-8", "replace"))
    raise
PY
  echo "request done elapsed_s=$(( $(date +%s) - start )) at $(date -Is)" >> "$DIR/summary.txt"
}
echo "=== phase1 cold start/request/save ==="
start_server "$DIR/server1.log"
wait_ready "$DIR/server1.log"
do_request "$DIR/request1.json"
for i in $(seq 1 180); do
  bytes=$(find "$CACHE" -type f -printf "%s\n" 2>/dev/null | awk "{s+=\$1} END{print s+0}")
  if grep -q "event=published" "$DIR/server1.log" && [ "$bytes" -gt 50000000 ]; then
    echo "disk published bytes=$bytes at wait_s=$i" >> "$DIR/summary.txt"
    break
  fi
  sleep 1
done
sleep 3
{
  echo "tokens=$(/app/gufo/extensions/nemochonk/build/tokenizer-test /home/slow/files/NemoChonk/tekken.json @$DIR/prompt.txt)"
  echo "cache files:"
  find "$CACHE" -maxdepth 2 -printf "%y %s %p\n" | sort
  echo "disk markers server1:"
  grep -E "disk_cache=|disk_capacity_bytes=|event=published|event=persistence|event=publication|event=disk_|cache=" "$DIR/server1.log" | tail -60 || true
} > "$DIR/after-save.txt"
stop_server
echo "=== phase2 restart/restore ==="
start_server "$DIR/server2.log"
wait_ready "$DIR/server2.log"
do_request "$DIR/request2.json"
cp "$DIR/prompt.txt" "$DIR/prompt-suffix.txt"
printf ' a' >> "$DIR/prompt-suffix.txt"
echo "=== phase2b restored-suffix retry ==="
do_request "$DIR/request3.json" "$DIR/prompt-suffix.txt"
{
  echo "disk markers server2:"
  grep -E "disk_cache=|disk_capacity_bytes=|event=disk_restore|event=restore|event=acquire|event=published|cache=" "$DIR/server2.log" | tail -140 || true
  echo "request2 body:"
  cat "$DIR/request2.json"
  echo
  echo "request3 body:"
  cat "$DIR/request3.json"
} > "$DIR/after-restore.txt"
stop_server
echo "DONE $(date -Is)" >> "$DIR/summary.txt"
