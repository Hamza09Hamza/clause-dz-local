#!/usr/bin/env python3
"""Run the decision exam against a local llama.cpp SystemOne endpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eval.decision_exam import _primary_probability, make_record  # noqa: E402
from legal_rag.clef_audit import ClefClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--model", default="clef-flash")
    parser.add_argument(
        "--exam",
        type=Path,
        default=ROOT / "output" / "decision_exam" / "pair_exam_contrast.json",
    )
    parser.add_argument("--variants", default="routed_counterfactual_en,routed_counterfactual_fr")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "decision_exam" / "clef-flash-q4-mac.json")
    args = parser.parse_args()

    client = ClefClient(args.url, args.model)
    items = json.loads(args.exam.read_text(encoding="utf-8"))
    variants = [part.strip() for part in args.variants.split(",") if part.strip()]
    rows = []
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("exam") == str(args.exam):
            rows = previous.get("rows", [])
    completed = {(row["variant"], row["case_index"]) for row in rows}
    started = time.time()
    for variant in variants:
        variant_started = time.time()
        for case_index, item in enumerate(items):
            if (variant, case_index) in completed:
                continue
            record, expression = make_record(item, variant)
            response = client.decide(record)
            probabilities = {
                question: answer.get("probabilities", {})
                for question, answer in response.get("answers", {}).items()
            }
            rows.append({
                "case_index": case_index,
                "variant": variant,
                "kind": item["kind"],
                "id": item["id"],
                "article_label": item.get("article_label"),
                "expected": item["expected"],
                "p_violation": _primary_probability(probabilities, expression),
                "probabilities": probabilities,
            })
            if len(rows) % 10 == 0:
                checkpoint = {
                    "model": "ggml-org/Clef-Flash-GGUF:Q4_K_M",
                    "exam": str(args.exam),
                    "variants": variants,
                    "requested_variants": variants,
                    "seconds": round(time.time() - started, 3),
                    "rows": rows,
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
            if (case_index + 1) % 10 == 0 or case_index + 1 == len(items):
                print(f"{variant}: {case_index + 1}/{len(items)}", flush=True)
        print(f"{variant}: {time.time() - variant_started:.1f}s", flush=True)

    payload = {
        "model": "ggml-org/Clef-Flash-GGUF:Q4_K_M",
        "exam": str(args.exam),
        "variants": variants,
        "requested_variants": variants,
        "seconds": round(time.time() - started, 3),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"seconds": payload["seconds"], "rows": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
