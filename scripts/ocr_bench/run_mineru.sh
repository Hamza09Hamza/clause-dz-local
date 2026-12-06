#!/usr/bin/env bash
# MinerU 4 local managed server (never --remote); wait until it reports ready.
set -x
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH COLUMNS=200
cd /content/ocr
for i in $(seq 1 60); do
  status=$(mineru server status 2>&1)
  echo "$status" | grep -iqE "parse.?server.*(ready|running)" && ! echo "$status" | grep -iq "not ready" && break
  sleep 10
done
echo "$status" | grep -iE "parse|ready|status" | head -10
start=$(date +%s)
for attempt in 1 2 3 4 5 6; do
  mineru parse 90-11.pdf --tier standard -p all --wait 3600 --force -o out/mineru-standard.md 2>&1 | tail -15 | tee /tmp/parse.out
  grep -q "not ready" /tmp/parse.out || break
  sleep 30
done
echo "MINERU_standard_SECONDS=$(( $(date +%s) - start ))"
ls -la out
echo ALL_DONE
