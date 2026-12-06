"""PaddleOCR-VL on Law 90-11, page by page, Markdown output."""
import time
from pathlib import Path

from paddleocr import PaddleOCRVL

out = Path("/content/ocr/out/paddlevl")
out.mkdir(parents=True, exist_ok=True)
pipeline = PaddleOCRVL()
start = time.time()
results = pipeline.predict("/content/ocr/90-11.pdf")
for index, result in enumerate(results, 1):
    result.save_to_markdown(save_path=str(out / f"page{index:02d}"))
    result.save_to_json(save_path=str(out / f"page{index:02d}"))
print(f"PADDLE_SECONDS={time.time() - start:.0f}", flush=True)
