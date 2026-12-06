#!/usr/bin/env python3
"""Paragraph-level pair exam: one paragraph of a contract clause against one law article.

Why: tiny models cannot find the one defective sentence inside a 500-1200 character multi-topic
clause. Here the unit is a paragraph (short paragraphs are joined with the one before), and the
defective paragraph of each reference defect was marked by hand (KEY regexes below).

  violation       key paragraph  x every acceptable article of that defect (meta-rules 135-137 excluded
                  unless they are the only grounds)
  hard_negative   (a) the other paragraphs of the same violating clause x the defect's main article
                  (b) every paragraph of the known-compliant clauses x the 3 articles retrieval pairs with it
  easy_negative   key paragraph x an unrelated article

Dev = items from the CDD (used to select prompts); test = items from the CDI (held out).
Usage: unit_exam.py build   -> eval/unit_exam.json   (needs the embedding server on :8081)
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from legal_rag import hunter  # noqa: E402
from legal_rag.chunking import split_contract_clauses  # noqa: E402
from legal_rag.extract import extract_text  # noqa: E402
from legal_rag.local_models import LocalModelClient  # noqa: E402
from retrieval_bench import CLAUSE_OF, META  # noqa: E402

# defect id -> regex that matches the defective paragraph (checked against the contract text)
KEY = {
    "L1_snmg": r"10000 Dinars", "L2_probation": r"15 mois", "L3_cdd_term_reason": r"15 mois",
    "L4_leave_cap": r"deux jours et demi", "L5_settlement_withheld": r"non établissement du Solde",
    "L6_termination_any_time": r"à tout moment", "L7_minimum_service": r"service minimum lors",
    "L8_employer_decisions": r"décisions de l.Employeur", "L9_availability": r"Demeurer au service|Se consacrer entièrement",
    "P1_weekly_48h": r"quarante-huit", "P2_daily_13h": r"treize \(13\) heures", "P3_snmg": r"vingt-deux mille",
    "P4_leave_18": r"un jour et demi", "P5_leave_waiver": r"renoncer", "P6_weekly_rest": r"supprimé par l.Employeur",
    "P7_unpaid_probation": r"n.est pas rémunérée", "P8_salary_retention": r"retenir tout ou partie",
    "P9_strike": r"rupture immédiate", "P10_dismissal_any_fault": r"pour toute faute",
}


def units_of(clause: dict) -> tuple[str, list[str]]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\s*\d+\.\d)", clause["text"]) if p.strip()]
    header, body = paragraphs[0], paragraphs[1:]
    if not body:  # single-paragraph clause: header and text share one block
        lines = clause["text"].strip().split("\n", 1)
        header, body = lines[0], [lines[1].strip()] if len(lines) > 1 else []
    units = []
    for number, paragraph in enumerate(body):
        if len(paragraph) < 25:
            continue
        if len(paragraph) < 90 and number > 0:  # a short paragraph is only meaningful with its predecessor
            paragraph = body[number - 1] + "\n" + paragraph
        units.append(paragraph)
    return header, units


def block(article: hunter.Article) -> str:
    card = article.card
    law = "Loi 90-11" if article.language == "ar" else "Décret 26-01"
    return f"{article.label} ({law})\n{card.get('translation_fr') or article.text}\nRègle : {card.get('rule_summary', '')}"


def build() -> None:
    articles = hunter.attach_cards(hunter.load_articles(Path(".legal-rag/legal.db")))
    applicable = [a for a in articles if a.card.get("applies_to_employment_contracts")]
    by_label = {a.label: a for a in applicable if a.language == "ar"}
    by_label["Article 1er"] = next(a for a in applicable if a.label == "Article 1er" and "24" in a.text and "000" in a.text)
    index = hunter.LawIndex(LocalModelClient(), articles)
    index.general = []
    rng = random.Random(11)
    out = {"dev": [], "test": []}
    for gold_path, mapping in CLAUSE_OF.items():
        split = "dev" if "cdd" in gold_path else "test"
        gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
        clauses = {c["reference"]: c for c in split_contract_clauses(extract_text(gold["contract"]))}

        def add(kind: str, defect: str, ref: str, unit: str, article: hunter.Article, expected: bool) -> None:
            out[split].append({"kind": kind, "id": defect, "clause_ref": ref, "clause": unit, "article": block(article),
                               "article_label": article.label, "chunk_id": article.chunk_id, "expected": expected})

        for item in gold["legal"]:
            ref = mapping[item["id"]]
            header, units = units_of(clauses[ref])
            key = [u for u in units if re.search(KEY[item["id"]], u, re.I | re.S)]
            assert key, f"no paragraph of {ref} matches {item['id']}"
            grounds = [by_label[a] for a in item["articles"] if a in by_label and a not in META] or \
                      [by_label[a] for a in item["articles"] if a in by_label]
            for unit in key:
                for article in grounds:
                    add("violation", item["id"], ref, f"{header}\n{unit}", article, True)
                near = {a.label for a in index.search(unit, 16)} | set(item["articles"])
                add("easy_negative", item["id"], ref, f"{header}\n{unit}",
                    rng.choice([a for a in applicable if a.label not in near and a.label not in META]), False)
            for unit in units:
                if unit not in key:
                    add("hard_negative", item["id"] + "_otherpara", ref, f"{header}\n{unit}", grounds[0], False)
        for trap in gold["known_false_positives"]:
            if trap["match"] != ["."]:
                continue
            header, units = units_of(clauses[trap["clause"]])
            for unit in units:
                for article in [a for a in index.search(unit, 8) if a.label not in META][:3]:
                    add("hard_negative", trap["id"], trap["clause"], f"{header}\n{unit}", article, False)
    items = out["dev"] + out["test"]
    Path("eval/unit_exam.json").write_text(json.dumps({"dev_count": len(out["dev"]), "items": items},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    for split in out:
        kinds = {k: sum(i["kind"] == k for i in out[split]) for k in ("violation", "hard_negative", "easy_negative")}
        print(split, kinds)


if __name__ == "__main__":
    build()
