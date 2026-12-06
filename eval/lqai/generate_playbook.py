#!/usr/bin/env python3
"""Generate an LQ.AI-format playbook from the law cards alone (no contract is shown).

This removes the author bias of a hand-written playbook: the model turns the
applicable articles into "standard positions" for a contract type, grouped by issue.
Usage: generate_playbook.py --chat-url URL --chat-model NAME --contract-type "contrat de travail" --output PB.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from legal_rag import hunter  # noqa: E402
from legal_rag.local_models import LocalModelClient  # noqa: E402

SYSTEM = """Tu es juriste en droit du travail algérien. À partir du RÉPERTOIRE d'articles fourni
(et de lui seul), rédige le « playbook » de contrôle d'un {contract_type} : la liste des points
qu'un juriste vérifie dans tout contrat de ce type. Chaque position :
- issue : le point contrôlé (court) ;
- standard_language : ce que le contrat doit respecter selon les articles (limites chiffrées
  incluses), rédigé comme une clause conforme ;
- detection_keywords : 3 à 6 mots français susceptibles d'apparaître dans la clause du contrat ;
- law_articles : les libellés exacts des articles du répertoire qui fondent la position.
Couvre tout ce que le répertoire impose ou interdit au contenu d'un contrat individuel
(formation du contrat, durée, essai, rémunération, temps de travail, repos, congés, droits
collectifs, discipline, rupture, paiements dus, nullité des clauses contraires). 12 à 20 positions.
Réponds en JSON : {"positions":[{"issue","standard_language","detection_keywords","law_articles"}]}"""

SCHEMA = {
    "type": "object",
    "properties": {"positions": {"type": "array", "minItems": 8, "maxItems": 22, "items": {
        "type": "object",
        "properties": {
            "issue": {"type": "string", "maxLength": 120},
            "standard_language": {"type": "string", "maxLength": 700},
            "detection_keywords": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "law_articles": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        },
        "required": ["issue", "standard_language", "detection_keywords", "law_articles"],
        "additionalProperties": False}}},
    "required": ["positions"],
    "additionalProperties": False,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--contract-type", default="contrat de travail (CDD ou CDI) du secteur privé")
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=3600)
    articles = [a for a in hunter.attach_cards(hunter.load_articles(Path(args.db)))
                if a.card.get("applies_to_employment_contracts")]
    digest = "\n".join(f"{a.label} : {a.card.get('rule_summary', '')}" for a in articles)
    result = hunter.ask_json(client, SYSTEM.replace("{contract_type}", args.contract_type),
                             f"RÉPERTOIRE :\n{digest}", SCHEMA, thinking=True, max_tokens=16000)
    known = {a.label for a in articles}

    def resolve(reference: str) -> str | None:
        """Map "Article 18", "Art. 18", "18" or "المادة 18" to the corpus label."""
        if reference in known:
            return reference
        if re.search(r"1er|premier|SNMG|26-01", reference, re.I):
            return "Article 1er" if "Article 1er" in known else None
        number = re.search(r"\d+", reference)
        return f"المادة {number.group(0)}" if number and f"المادة {number.group(0)}" in known else None

    for position in result["positions"]:
        position["law_articles"] = [r for r in (resolve(x) for x in position["law_articles"]) if r]
        position["fallback_tiers"] = []
    playbook = {"name": f"Playbook généré — {args.contract_type}", "generated_by": args.chat_model,
                "positions": result["positions"]}
    Path(args.output).write_text(json.dumps(playbook, ensure_ascii=False, indent=2), encoding="utf-8")
    for position in result["positions"]:
        print(f"- {position['issue']}  {position['law_articles']}")


if __name__ == "__main__":
    main()
