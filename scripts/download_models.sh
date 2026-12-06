#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/models"
mkdir -p "$MODEL_DIR"

CHAT_FILE="$MODEL_DIR/Qwen3-8B-Q4_K_M.gguf"
EMBED_FILE="$MODEL_DIR/Qwen3-Embedding-0.6B-Q8_0.gguf"

curl -L --fail --continue-at - --progress-bar \
  -o "$CHAT_FILE" \
  "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf"
curl -L --fail --continue-at - --progress-bar \
  -o "$EMBED_FILE" \
  "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf"

verify_hash() {
  local expected="$1"
  local file="$2"
  local actual
  actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    printf 'Checksum mismatch for %s\nExpected: %s\nActual:   %s\n' \
      "$file" "$expected" "$actual" >&2
    exit 1
  fi
}

verify_hash "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785" "$CHAT_FILE"
verify_hash "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439" "$EMBED_FILE"

printf 'Models downloaded and checksums verified.\n'

