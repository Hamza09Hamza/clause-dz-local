#!/usr/bin/env bash
# Install vLLM (once) and serve MODEL on 127.0.0.1:8000 (reach it only via SSH tunnel).
# Usage: serve_vllm.sh MODEL SERVED_NAME MAX_LEN [extra vllm args...]
MODEL=$1; NAME=$2; MAXLEN=$3; shift 3; REASONING=${REASONING-qwen3}
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH HF_HUB_ENABLE_HF_TRANSFER=1 PATH=/content/vllmenv/bin:$PATH
if [ ! -x /content/vllmenv/bin/vllm ]; then
  pip install -q uv
  uv venv /content/vllmenv --python 3.12
  uv pip install --python /content/vllmenv/bin/python vllm hf_transfer 2>&1 | tail -2
fi
pkill -f "vllm serve" ; sleep 3
/content/vllmenv/bin/vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name "$NAME" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization 0.92 ${REASONING:+--reasoning-parser $REASONING} "$@"
