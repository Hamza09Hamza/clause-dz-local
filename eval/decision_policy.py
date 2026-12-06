#!/usr/bin/env python3
"""Apply the prototype bilingual Clef gate to saved decision-model probabilities.

The policy deliberately routes rather than makes a final legal finding:

* priority_review: high score in either English or French schema;
* review: plausible candidate for the slower verifier;
* reject_pair: sufficiently irrelevant/compliant to skip the verifier.

Usage:
    python eval/decision_policy.py output/decision_exam/clef-flash-routed.json \
      --output output/decision_exam/clef-routed-policy.json

    python eval/decision_policy.py output/decision_exam/clef-flash-adversarial.json \
      --variants routed_counterfactual_en,routed_counterfactual_fr \
      --review-threshold 0.20 --priority-threshold 0.35 \
      --output output/decision_exam/clef-counterfactual-policy.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_policy(
    payload: dict[str, Any],
    review_threshold: float,
    priority_threshold: float,
    variants: tuple[str, str] = ("routed_en", "routed_fr"),
) -> dict[str, Any]:
    indexed = {}
    for variant in variants:
        variant_rows = [row for row in payload["rows"] if row["variant"] == variant]
        indexed[variant] = {
            int(row.get("case_index", ordinal)): row for ordinal, row in enumerate(variant_rows)
        }
    if not all(indexed.values()) or set(indexed[variants[0]]) != set(indexed[variants[1]]):
        raise ValueError(f"result must contain aligned {variants[0]} and {variants[1]} rows")

    routed = []
    for key in sorted(indexed[variants[0]]):
        left, right = indexed[variants[0]][key], indexed[variants[1]][key]
        score = max(left["p_violation"], right["p_violation"])
        route = (
            "priority_review"
            if score >= priority_threshold
            else "review"
            if score >= review_threshold
            else "reject_pair"
        )
        routed.append(
            {
                "kind": left["kind"],
                "case_index": key,
                "id": left["id"],
                "article_label": left.get("article_label"),
                "expected": left["expected"],
                "score": round(score, 6),
                "score_en": round(left["p_violation"], 6),
                "score_fr": round(right["p_violation"], 6),
                "route": route,
            }
        )

    totals = {}
    for route in ("priority_review", "review", "reject_pair"):
        rows = [row for row in routed if row["route"] == route]
        totals[route] = {
            "pairs": len(rows),
            "violations": sum(row["expected"] for row in rows),
            "negatives": sum(not row["expected"] for row in rows),
        }
    retained = [row for row in routed if row["route"] != "reject_pair"]
    positives = sum(row["expected"] for row in routed)
    return {
        "policy": f"bilingual-max-v1:{variants[0]}+{variants[1]}",
        "model": payload.get("model"),
        "variants": list(variants),
        "thresholds": {"review": review_threshold, "priority_review": priority_threshold},
        "metrics": {
            "pairs": len(routed),
            "retained_pairs": len(retained),
            "reduction": round(1 - len(retained) / len(routed), 6),
            "violation_recall": round(sum(row["expected"] for row in retained) / positives, 6),
            "negative_pairs_retained": sum(not row["expected"] for row in retained),
        },
        "routes": totals,
        "rows": sorted(routed, key=lambda row: (-row["score"], row["id"], row["article_label"] or "")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--review-threshold", type=float, default=0.30)
    parser.add_argument("--priority-threshold", type=float, default=0.50)
    parser.add_argument(
        "--variants",
        default="routed_en,routed_fr",
        help="two aligned variants to combine with max probability",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    variants = tuple(part.strip() for part in args.variants.split(",") if part.strip())
    if len(variants) != 2:
        parser.error("--variants requires exactly two comma-separated variants")
    payload = json.loads(args.result.read_text(encoding="utf-8"))
    policy = build_policy(
        payload,
        args.review_threshold,
        args.priority_threshold,
        variants=variants,
    )
    rendered = json.dumps(policy, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(json.dumps({"policy": policy["policy"], **policy["metrics"], "routes": policy["routes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
