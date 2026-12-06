#!/usr/bin/env bash
# PaddleOCR-VL in an isolated venv: paddlepaddle-gpu's NCCL breaks Colab's torch.
set -x
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH
cd /content/ocr
ls /content/wheels
pip install -q uv
rm -rf /content/paddleenv; uv venv /content/paddleenv --python /usr/bin/python3.13
PY=/content/paddleenv/bin/python
uv pip install --python $PY /content/wheels/paddlepaddle_gpu-*.whl "paddleocr[doc-parser]" 2>&1 | tail -3 \
  || uv pip install --python $PY "paddlepaddle-gpu" "paddleocr[doc-parser]" --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ --index-strategy unsafe-best-match 2>&1 | tail -3
$PY -c "import paddle; paddle.utils.run_check()" 2>&1 | tail -2
$PY run_paddle.py 2>&1 | grep -v Warning | tail -30
find out -name "*.md" | head
echo ALL_DONE
