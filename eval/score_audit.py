#!/usr/bin/env python3
"""Score an audit report against the reference defect list.

Usage: score_audit.py report.json [more reports...] [--gold eval/gold_cdd.json] [--verbose]

A legal defect counts as *detected* when some finding's text matches it, and as
*grounded* when that same finding cites one of the acceptable articles. Findings
matching no reference item are listed so false positives can be reviewed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def finding_text(finding: dict) -> str:
    keys = ("title", "issue", "problem", "analysis", "contract_quote", "contract_excerpt",
            "contract_reference", "clause", "topic", "explanation", "suggested_fix", "recommendation")
    return " \n ".join(str(finding.get(key, "")) for key in keys) + " \n " + " \n ".join(finding.get("merged", []))


def finding_articles(finding: dict) -> set[str]:
    citations = finding.get("legal_basis") or finding.get("legal_evidence") or finding.get("evidence") or []
    return {str(item.get("article") or "").strip() for item in citations if isinstance(item, dict)}


def load_findings(path: Path) -> list[dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    findings = report.get("findings", report if isinstance(report, list) else [])
    # Only defects count; legacy reports also contain "compliant" verdicts.
    return [f for f in findings if f.get("status", "non_compliant") not in {"compliant"}]


def report_review(path: Path) -> list[dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return report.get("to_review", []) if isinstance(report, dict) else []


def score(path: Path, gold: dict, verbose: bool) -> dict:
    findings = load_findings(path)
    texts = [finding_text(f) for f in findings]
    used: set[int] = set()
    legal_rows, drafting_rows = [], []
    points = grounded_points = total = 0
    for item in gold["legal"]:
        total += item["weight"]
        hits = [i for i, text in enumerate(texts) if any(re.search(p, text, re.I | re.S) for p in item["match"])]
        grounded = [i for i in hits if finding_articles(findings[i]) & set(item["articles"])]
        used.update(hits)
        if hits:
            points += item["weight"]
        if grounded:
            grounded_points += item["weight"]
        legal_rows.append((item["id"], bool(hits), bool(grounded)))
    for item in gold["drafting"]:
        hits = [i for i, text in enumerate(texts) if any(re.search(p, text, re.I | re.S) for p in item["match"])]
        used.update(hits)
        drafting_rows.append((item["id"], bool(hits)))
    false_positives = []
    for i, finding in enumerate(findings):
        if i in used or finding.get("category", "legal_conflict") != "legal_conflict":
            continue
        for fp in gold.get("known_false_positives", []):
            if finding.get("contract_reference") == fp["clause"] and any(re.search(p, texts[i], re.I | re.S) for p in fp["match"]):
                false_positives.append(fp["id"])
                used.add(i)
                break
    unmatched = [findings[i] for i in range(len(findings)) if i not in used]
    review = report_review(path)
    review_hits = [item["id"] for item in gold["legal"]
                   if any(any(re.search(p, finding_text(r), re.I | re.S) for p in item["match"]) for r in review)
                   and not any(row[0] == item["id"] and row[2] for row in legal_rows)]
    result = {
        "report": str(path),
        "findings": len(findings),
        "legal_detected": sum(1 for _, hit, _ in legal_rows if hit),
        "legal_grounded": sum(1 for _, _, g in legal_rows if g),
        "legal_total": len(gold["legal"]),
        "weighted_grounded": f"{grounded_points}/{total}",
        "drafting_detected": sum(1 for _, hit in drafting_rows if hit),
        "drafting_total": len(gold["drafting"]),
        "unmatched": len(unmatched),
        "false_positives": false_positives,
        "review_tier": review_hits,
        "legal_rows": legal_rows,
        "drafting_rows": drafting_rows,
        "unmatched_titles": [str(f.get("title") or f.get("issue") or f.get("topic") or finding_text(f)[:90]) for f in unmatched],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--gold", default=str(Path(__file__).with_name("gold_cdd.json")))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    for report in args.reports:
        r = score(Path(report), gold, args.verbose)
        print(f"{Path(r['report']).name}: legal grounded {r['legal_grounded']}/{r['legal_total']} "
              f"(detected {r['legal_detected']}), weighted {r['weighted_grounded']}, "
              f"drafting {r['drafting_detected']}/{r['drafting_total']}, findings {r['findings']}, "
              f"known-FP {len(r['false_positives'])}, unmatched {r['unmatched']}"
              + (f", +review-tier {r['review_tier']}" if r["review_tier"] else ""))
        if args.verbose:
            for name, hit, grounded in r["legal_rows"]:
                print(f"   {'✔' if grounded else ('~' if hit else '✘')} {name}")
            for name, hit in r["drafting_rows"]:
                print(f"   {'✔' if hit else '✘'} {name}")
            for title in r["unmatched_titles"]:
                print(f"   ? {title}")


if __name__ == "__main__":
    main()
