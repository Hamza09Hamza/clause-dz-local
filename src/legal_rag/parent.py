"""Parent model: reads the swarm's answers and decides which defects are real.

The swarm (swarm.py) flags many (clause, article) pairs, each with a short explanation from a
small model. The parent gets, for every clause that was flagged at least once, the full clause and
the full text of every article the swarm cited, plus the swarm's explanations, and returns the final
defects: it merges duplicates, drops claims the article text does not support, and writes one clear
finding per defect. It cannot cite an article the swarm did not surface, so it is a reviewer, not a
second auditor.

Usage:
  python -m legal_rag.parent SWARM_REPORT.json --chat-url URL --chat-model NAME [--all-flags] --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hunter
from .chunking import split_contract_clauses
from .extract import extract_text
from .local_models import LocalModelClient

SYSTEM = """Tu es un avocat senior en droit du travail algérien. Une équipe d'assistants juniors a comparé
UNE clause d'un contrat de travail à de nombreux articles de loi. Ils signalent des violations, mais
ils se trompent parfois (article hors sujet, limite mal lue, clause conforme jugée fautive) et signalent
souvent le même défaut à travers plusieurs articles voisins.

Tu reçois la clause complète, le texte des articles cités et les explications des assistants.
Décide toi-même, d'après le texte de la clause et celui des articles :
- regroupe les signalements qui décrivent le même défaut ;
- écarte ceux que le texte de l'article ne soutient pas ;
- pour chaque défaut réel : un titre court, la citation exacte (mot pour mot) de la clause, le
  problème expliqué en une ou deux phrases, et les clés des 1 à 3 articles qui le fondent.
Ne cite que les clés fournies. Si aucun signalement n'est fondé, renvoie une liste vide.
Réponds en JSON : {"defects":[{"title","contract_quote","problem","article_keys","severity"}]}
Rédige tout en français."""

SCHEMA = {"type": "object",
          "properties": {"defects": {"type": "array", "maxItems": 8, "items": {
              "type": "object",
              "properties": {"title": {"type": "string", "maxLength": 140},
                             "contract_quote": {"type": "string", "maxLength": 300},
                             "problem": {"type": "string", "maxLength": 700},
                             "article_keys": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                             "severity": {"enum": ["high", "medium", "low"]}},
              "required": ["title", "contract_quote", "problem", "article_keys", "severity"],
              "additionalProperties": False}}},
          "required": ["defects"], "additionalProperties": False}


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal_rag.parent")
    parser.add_argument("swarm_report")
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--all-flags", action="store_true",
                        help="show stage-1 flags too (default: only pairs confirmed by the swarm's stage 2)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    swarm = json.loads(Path(args.swarm_report).read_text(encoding="utf-8"))
    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=3600)
    actual = hunter.served_model(client)
    hunter.log(f"parent {args.chat_url} serves: {actual}")
    started = time.time()
    articles = hunter.attach_cards(hunter.load_articles(Path(args.db)))
    by_id = {a.chunk_id: a for a in articles}
    clauses = split_contract_clauses(extract_text(swarm["contract"]))
    clause_by_ref = {c["reference"]: c for c in clauses}

    per_clause: dict[str, list[dict]] = defaultdict(list)
    for pair in swarm["pair_results"]:
        if args.all_flags or pair["confirmed"]:
            per_clause[pair["clause"]].append(pair)
    hunter.log(f"{sum(len(v) for v in per_clause.values())} swarm flags on {len(per_clause)} clauses")

    def review(item: tuple[str, list[dict]]) -> list[dict]:
        ref, pairs = item
        keys = {f"A{n}": p for n, p in enumerate(pairs, 1)}
        blocks = []
        for key, pair in keys.items():
            article = by_id[pair["article_id"]]
            explanations = [e["explanation"] for e in (pair["stage1"], pair["stage2"]) if e and e.get("explanation")]
            blocks.append(f"[{key}] {article.label} — {article.card.get('translation_fr') or article.text}\n"
                          f"Assistants : {' | '.join(explanations)}")
        user = f"CLAUSE ({ref}) :\n{clause_by_ref[ref]['text']}\n\nSIGNALEMENTS :\n" + "\n\n".join(blocks)
        try:
            result = hunter.ask_json(client, SYSTEM, user, SCHEMA, thinking=True, max_tokens=12000)
        except Exception as exc:
            hunter.log(f"{ref}: parent failed: {exc}")
            return []
        defects = []
        for defect in result.get("defects", []):
            defect["article_ids"] = [keys[k]["article_id"] for k in defect.pop("article_keys", []) if k in keys]
            defect.update(category="legal_conflict", contract_reference=ref, source="parent")
            defects.append(defect)
        hunter.log(f"{ref}: {len(pairs)} flags -> {len(defects)} defect(s)")
        return defects

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        candidates = [d for batch in pool.map(review, sorted(per_clause.items())) for d in batch]

    class Corpus:
        pass

    Corpus.by_id = by_id
    findings = hunter.finalize(candidates, Corpus, clauses)
    report = {"contract": swarm["contract"], "model": args.chat_model, "served_model": actual,
              "method": f"parent over [{swarm.get('method')}] all_flags={args.all_flags}",
              "seconds": round(time.time() - started), "swarm": swarm.get("swarm"),
              "swarm_findings": len(swarm.get("findings", [])), "parent_findings": len(findings),
              "findings": findings, "to_review": [], "not_assessed": [], "rejected": []}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output).with_suffix(".md").write_text(hunter.render_markdown(report), encoding="utf-8")
    hunter.log(f"done in {report['seconds']}s: {len(findings)} findings -> {args.output}")


if __name__ == "__main__":
    main()
