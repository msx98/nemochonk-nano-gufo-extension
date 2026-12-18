#!/bin/sh
set -eu
DIR=/app/gufo/extensions/nemochonk/research/vision-e2e
CACHE=/home/models/rocbox/cache/gufo-nemochonk-vision-e2e-fresh
LOG="$DIR/fresh-server.log"
BASE=http://127.0.0.1:18209
rm -rf "$CACHE"
rm -f "$LOG" "$DIR/fresh-ready.json" "$DIR/fresh-text-response.json" \
  "$DIR/fresh-text-headers.txt" "$DIR/fresh-text-status.txt" \
  "$DIR/fresh-image-response.json" "$DIR/fresh-image-headers.txt" \
  "$DIR/fresh-image-status.txt" "$DIR/fresh-image2-response.json" \
  "$DIR/fresh-image2-status.txt" "$DIR/fresh-memory.txt" \
  "$DIR/fresh-maps-before.txt" "$DIR/fresh-maps-after-text.txt" \
  "$DIR/fresh-maps-after-image.txt" "$DIR/fresh-maps-after-image2.txt" \
  "$DIR/fresh-server-exit.txt"
nohup /app/gufo/gufo-runtime.sh serve llm --model /home/slow/files/NemoChonk \
  --context 16384 --sessions 1 --speculative off \
  --cache-ram-bytes 1073741824 --cache-disk "$CACHE" \
  --cache-disk-bytes 1073741824 --served-model-name NemoChonk-Nano \
  --host 127.0.0.1 --port 18209 > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$DIR/fresh-pid"
echo "fresh-e2e launched pid=$PID"
READY=0
i=0
while [ "$i" -lt 180 ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "fresh-e2e server exited before ready"
    break
  fi
  CODE=$(curl -sS -m 3 -o "$DIR/fresh-ready.json" -w '%{http_code}' "$BASE/ready" 2>/dev/null || true)
  if [ "$CODE" = "200" ]; then
    echo "fresh-e2e ready after polls=$i"
    READY=1
    break
  fi
  i=$((i + 1))
  sleep 5
done
if [ "$READY" -ne 1 ]; then
  echo "fresh-e2e FAILED to become ready"
  tail -40 "$LOG"
  kill -TERM "$PID" 2>/dev/null || true
  exit 1
fi
grep -c libnemochonk_vision "/proc/$PID/maps" > "$DIR/fresh-maps-before.txt" || true
{
  echo "before-text"
  ps -p "$PID" -o pid,etime,rss,vsz,stat
  free -h
} > "$DIR/fresh-memory.txt"
TEXT_CODE=$(curl -sS -m 120 -D "$DIR/fresh-text-headers.txt" -o "$DIR/fresh-text-response.json" \
  -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary @"$DIR/text-request-fresh.json" "$BASE/v1/chat/completions")
echo "$TEXT_CODE" > "$DIR/fresh-text-status.txt"
echo "fresh-e2e text request status=$TEXT_CODE"
grep -c libnemochonk_vision "/proc/$PID/maps" > "$DIR/fresh-maps-after-text.txt" || true
{
  echo "after-text"
  ps -p "$PID" -o pid,etime,rss,vsz,stat
  free -h
} >> "$DIR/fresh-memory.txt"
IMAGE_START=$(date +%s)
IMAGE_CODE=$(curl -sS -m 600 -D "$DIR/fresh-image-headers.txt" -o "$DIR/fresh-image-response.json" \
  -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary @"$DIR/image-request-fresh.json" "$BASE/v1/chat/completions")
echo "$IMAGE_CODE" > "$DIR/fresh-image-status.txt"
IMAGE_END=$(date +%s)
echo "fresh-e2e image request status=$IMAGE_CODE seconds=$((IMAGE_END - IMAGE_START))"
grep -c libnemochonk_vision "/proc/$PID/maps" > "$DIR/fresh-maps-after-image.txt" || true
{
  echo "after-image"
  ps -p "$PID" -o pid,etime,rss,vsz,stat
  free -h
  grep libnemochonk_vision "/proc/$PID/maps" || true
} >> "$DIR/fresh-memory.txt"
sleep 2
IMAGE2_CODE=$(curl -sS -m 600 -o "$DIR/fresh-image2-response.json" \
  -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary @"$DIR/image-request-fresh.json" "$BASE/v1/chat/completions")
echo "$IMAGE2_CODE" > "$DIR/fresh-image2-status.txt"
echo "fresh-e2e image2 request status=$IMAGE2_CODE"
grep -c libnemochonk_vision "/proc/$PID/maps" > "$DIR/fresh-maps-after-image2.txt" || true
kill -TERM "$PID"
WAITED=0
while kill -0 "$PID" 2>/dev/null && [ "$WAITED" -lt 60 ]; do
  WAITED=$((WAITED + 1))
  sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
  echo "fresh-e2e server still alive after SIGTERM seconds=$WAITED" > "$DIR/fresh-server-exit.txt"
  kill -KILL "$PID" 2>/dev/null || true
else
  echo "fresh-e2e server stopped after SIGTERM seconds=$WAITED" > "$DIR/fresh-server-exit.txt"
fi
echo "fresh-e2e complete statuses text=$TEXT_CODE image=$IMAGE_CODE image2=$IMAGE2_CODE"
