"""Contrast cards (v2): per-article material that lets a tiny model judge by analogy.

For every applicable article a larger model writes, from the law text ALONE (no contract is shown):
  rule        one checkable sentence with the numbers and the prohibited behaviour
  violating   an invented contract clause that breaks the article
  compliant   an invented clause on the same subject that respects it
  unrelated   an invented clause about a different subject (so "same subject?" can be taught)
Output: .legal-rag/cards_v2.json {chunk_id: {...}}

Usage: python -m legal_rag.cards_v2 --chat-url URL --chat-model NAME [--workers 16]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hunter
from .local_models import LocalModelClient

OUT = Path(".legal-rag/cards_v2.json")

SYSTEM = """Tu aides à tester la conformité de contrats de travail algériens. Pour l'article de loi fourni,
rédige (en français, style d'un contrat de travail, une ou deux phrases chacune) :
- rule : la règle vérifiable en une phrase, avec ses chiffres (durées, montants, pourcentages) et ce qui est interdit ou obligatoire ;
- violating : une clause de contrat inventée, réaliste, qui VIOLE clairement cet article (chiffres concrets si la règle en comporte) ;
- compliant : une clause inventée sur le MÊME sujet qui RESPECTE l'article (par exemple plus favorable au salarié) ;
- unrelated : une clause inventée sur un SUJET DIFFÉRENT (par exemple confidentialité, lieu de travail, remise de documents), sans rapport avec l'article.
Les clauses inventées ne doivent pas recopier le texte de la loi. Si l'article ne pose aucune règle qu'un contrat puisse violer,
mets violating et compliant à "" .
Réponds en JSON : {"rule","violating","compliant","unrelated"}"""

SCHEMA = {"type": "object",
          "properties": {k: {"type": "string", "maxLength": 420} for k in ("rule", "violating", "compliant", "unrelated")},
          "required": ["rule", "violating", "compliant", "unrelated"], "additionalProperties": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=1800)
    articles = [a for a in hunter.attach_cards(hunter.load_articles(Path(args.db)))
                if a.card.get("applies_to_employment_contracts")]
    cards = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [a for a in articles if a.chunk_id not in cards]
    hunter.log(f"{len(cards)} cached, {len(todo)} articles to write")

    def one(article: hunter.Article) -> tuple[str, dict | None]:
        user = f"ARTICLE : {article.label}\nTEXTE :\n{article.card.get('translation_fr') or article.text}"
        try:
            card = hunter.ask_json(client, SYSTEM, user, SCHEMA, thinking=True, max_tokens=6000)
            card["model"] = args.chat_model
            return article.chunk_id, card
        except Exception as exc:
            hunter.log(f"{article.label}: {exc}")
            return article.chunk_id, None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (chunk_id, card) in enumerate(pool.map(one, todo), 1):
            if card:
                cards[chunk_id] = card
            if n % 20 == 0:
                OUT.write_text(json.dumps(cards, ensure_ascii=False, indent=1))
                hunter.log(f"{n}/{len(todo)}")
    OUT.write_text(json.dumps(cards, ensure_ascii=False, indent=1))
    hunter.log(f"done: {len(cards)} cards -> {OUT}")


if __name__ == "__main__":
    main()
