#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT_DIR/.legal-rag/run"
LLAMA_SERVER="${LLAMA_SERVER:-/opt/homebrew/bin/llama-server}"
CLEF_PORT="${CLEF_PORT:-8082}"
APP_PORT="${APP_PORT:-8765}"
CLEF_STARTED=0

mkdir -p "$RUN_DIR"

cleanup() {
  if [[ "$CLEF_STARTED" == "1" ]] && [[ -f "$RUN_DIR/clef-ui.pid" ]]; then
    pid="$(<"$RUN_DIR/clef-ui.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid"
    fi
    rm -f "$RUN_DIR/clef-ui.pid"
  fi
}
trap cleanup EXIT INT TERM

if ! curl -fsS --max-time 2 "http://127.0.0.1:${CLEF_PORT}/health" >/dev/null 2>&1; then
  if [[ ! -x "$LLAMA_SERVER" ]]; then
    printf 'llama-server not found: %s\n' "$LLAMA_SERVER" >&2
    exit 1
  fi
  printf 'Starting the local Clef model…\n'
  nohup "$LLAMA_SERVER" \
    -hf ggml-org/Clef-Flash-GGUF:Q4_K_M \
    --host 127.0.0.1 --port "$CLEF_PORT" \
    --ctx-size 4096 --batch-size 2048 --ubatch-size 2048 \
    --parallel 1 --n-gpu-layers 99 --threads 8 \
    >"$RUN_DIR/clef-ui.log" 2>&1 &
  printf '%s\n' "$!" >"$RUN_DIR/clef-ui.pid"
  CLEF_STARTED=1
  for _ in {1..180}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:${CLEF_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  if ! curl -fsS --max-time 2 "http://127.0.0.1:${CLEF_PORT}/health" >/dev/null 2>&1; then
    printf 'Clef did not become ready. See %s\n' "$RUN_DIR/clef-ui.log" >&2
    exit 1
  fi
fi

printf 'Open http://127.0.0.1:%s\n' "$APP_PORT"
if command -v open >/dev/null 2>&1; then
  (sleep 1; open "http://127.0.0.1:${APP_PORT}") &
fi
cd "$ROOT_DIR"
PYTHONPATH=src exec python3 -m legal_rag.web_app --port "$APP_PORT"
