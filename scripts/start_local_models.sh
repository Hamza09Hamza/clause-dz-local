#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT_DIR/.legal-rag/run"
MODEL_DIR="$ROOT_DIR/models"
LLAMA_SERVER="${LLAMA_SERVER:-/opt/homebrew/bin/llama-server}"

CHAT_MODEL="$MODEL_DIR/Qwen3-8B-Q4_K_M.gguf"
EMBED_MODEL="$MODEL_DIR/Qwen3-Embedding-0.6B-Q8_0.gguf"

for required in "$LLAMA_SERVER" "$CHAT_MODEL" "$EMBED_MODEL"; do
  if [[ ! -e "$required" ]]; then
    printf 'Missing required file: %s\n' "$required" >&2
    exit 1
  fi
done

mkdir -p "$RUN_DIR"

if [[ -f "$RUN_DIR/chat.pid" ]] && kill -0 "$(<"$RUN_DIR/chat.pid")" 2>/dev/null; then
  printf 'Chat server is already running.\n'
else
  nohup "$LLAMA_SERVER" \
    --model "$CHAT_MODEL" \
    --host 127.0.0.1 --port 8080 \
    --ctx-size 16384 --parallel 1 --n-gpu-layers 99 --threads 8 --jinja \
    >"$RUN_DIR/chat.log" 2>&1 &
  printf '%s\n' "$!" >"$RUN_DIR/chat.pid"
fi

if [[ -f "$RUN_DIR/embedding.pid" ]] && kill -0 "$(<"$RUN_DIR/embedding.pid")" 2>/dev/null; then
  printf 'Embedding server is already running.\n'
else
  nohup "$LLAMA_SERVER" \
    --model "$EMBED_MODEL" \
    --host 127.0.0.1 --port 8081 \
    --embedding --pooling last --ubatch-size 8192 \
    --ctx-size 8192 --parallel 1 --n-gpu-layers 99 --threads 8 \
    >"$RUN_DIR/embedding.log" 2>&1 &
  printf '%s\n' "$!" >"$RUN_DIR/embedding.pid"
fi

printf 'Local model servers started. Logs: %s\n' "$RUN_DIR"

