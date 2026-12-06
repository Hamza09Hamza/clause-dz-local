#!/usr/bin/env python3
"""Aggregate scored runs into one table per configuration (mean over repeated runs).

Usage: summarize.py  (reads output/runs/*.json, groups by the name before -rN)
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import score_audit  # noqa: E402

GOLDS = {"cdd": json.loads(Path("eval/gold_cdd.json").read_text()), "cdi": json.loads(Path("eval/gold_cdi.json").read_text())}


def main() -> None:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted(Path("output/runs").glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(report, dict) or "findings" not in report:
            continue
        contract = "cdi" if "cdi" in str(report.get("contract", "")) else "cdd"
        name = re.sub(r"-r\d+$", "", path.stem)
        result = score_audit.score(path, GOLDS[contract], False)
        result["seconds"] = report.get("seconds")
        result["served"] = report.get("served_model") or report.get("model")
        groups[(contract, name)].append(result)
    print(f"{'contract':<4} {'configuration':<34} {'n':>2} {'legal grounded':>15} {'weighted':>9} {'drafting':>9} "
          f"{'known FP':>8} {'unmatched':>9} {'minutes':>7}")
    for (contract, name), rows in sorted(groups.items()):
        n = len(rows)
        mean = lambda key: sum(r[key] for r in rows) / n
        weighted = sum(int(r["weighted_grounded"].split("/")[0]) for r in rows) / n
        total = rows[0]["weighted_grounded"].split("/")[1]
        seconds = [r["seconds"] for r in rows if r["seconds"]]
        minutes = f"{sum(seconds) / len(seconds) / 60:.0f}" if seconds else "?"
        print(f"{contract:<4} {name:<34} {n:>2} {mean('legal_grounded'):>9.1f}/{rows[0]['legal_total']:<5} "
              f"{weighted:>5.1f}/{total:<3} {mean('drafting_detected'):>5.1f}/{rows[0]['drafting_total']:<3} "
              f"{sum(len(r['false_positives']) for r in rows) / n:>8.1f} {mean('unmatched'):>9.1f} {minutes:>7}")


if __name__ == "__main__":
    main()
