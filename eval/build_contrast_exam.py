#!/usr/bin/env python3
"""Attach law-only contrast cards and stable article ids to the pair exam.

The contrast cards were generated from each law article before the contract was
shown to the model. Matching uses article label plus token overlap with the stored
article text/translation; it does not inspect the expected verdict.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def words(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"\w{3,}", text)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exam", type=Path, default=ROOT / "eval" / "pair_exam.json")
    parser.add_argument("--db", type=Path, default=ROOT / ".legal-rag" / "legal.db")
    parser.add_argument("--cards", type=Path, default=ROOT / ".legal-rag" / "cards.json")
    parser.add_argument("--contrasts", type=Path, default=ROOT / ".legal-rag" / "cards_v2.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "decision_exam" / "pair_exam_contrast.json")
    args = parser.parse_args()

    items = json.loads(args.exam.read_text(encoding="utf-8"))
    cards = json.loads(args.cards.read_text(encoding="utf-8"))
    contrasts = json.loads(args.contrasts.read_text(encoding="utf-8"))
    connection = sqlite3.connect(args.db)
    rows = connection.execute("SELECT id, article, text FROM chunks").fetchall()
    by_label: dict[str, list[tuple[str, str]]] = {}
    for chunk_id, label, text in rows:
        by_label.setdefault(label or "non étiqueté", []).append((chunk_id, text))

    missing = []
    enriched = []
    for index, item in enumerate(items):
        candidates = by_label.get(item["article_label"], [])
        target = words(item["article"])

        def similarity(candidate: tuple[str, str]) -> tuple[float, int]:
            chunk_id, original = candidate
            card = cards.get(chunk_id, {})
            candidate_words = words(original + " " + card.get("translation_fr", "") + " " + card.get("rule_summary", ""))
            overlap = len(target & candidate_words)
            return overlap / max(1, len(target | candidate_words)), overlap

        chosen = max(candidates, key=similarity, default=None)
        if chosen is None or chosen[0] not in contrasts:
            missing.append((index, item["article_label"]))
            enriched.append(dict(item, case_index=index))
            continue
        chunk_id = chosen[0]
        enriched.append(
            dict(
                item,
                case_index=index,
                article_id=chunk_id,
                article_contrasts={
                    key: contrasts[chunk_id].get(key, "")
                    for key in ("rule", "violating", "compliant", "unrelated")
                },
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(enriched)} cases to {args.output}; missing contrast cards: {len(missing)}")
    if missing:
        print(missing)


if __name__ == "__main__":
    main()
