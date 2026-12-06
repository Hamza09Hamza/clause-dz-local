"""Full-read audit: the whole law and the whole contract in one context, no retrieval.

This mimics how a frontier model reviewed the files: it reads every article of the
supplied texts and the complete contract, then reasons once over everything. Only
two guardrails from the hunter are kept: each legal finding must quote the contract
verbatim and cite an article that exists in the corpus (code-checked).

Usage:
  python -m legal_rag.fullread CONTRACT --chat-url URL --chat-model NAME
      [--law applicable|all|original] [--passes N] [--effort high] --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hunter
from .chunking import split_contract_clauses
from .extract import extract_text
from .local_models import LocalModelClient

SYSTEM = """Tu es un avocat expert en droit du travail algérien. On te remet :
1. le TEXTE INTÉGRAL des textes de loi fournis par le client (chaque article porte une clé : [A41] = article 41 de la loi 90-11, [Jn] = extrait du Journal officiel) ;
2. le CONTRAT de travail complet.

Lis toute la loi et tout le contrat, puis rédige l'avis que tu donnerais avant signature :
- Parcours le contrat clause par clause ET dans son ensemble (combinaisons de clauses, type
  de contrat, hiérarchie des normes : un contrat ne peut pas rendre la situation du salarié
  moins favorable que la loi, ni soumettre le salarié aux seules décisions de l'employeur).
- Compare chaque chiffre (salaire, durées, essai, congés, heures) aux limites des textes.
- Ne retiens que les irrégularités fondées sur les TEXTES FOURNIS : chaque constat juridique
  cite 1 à 3 clés ([A..] ou [J..]) qui le fondent. Tes connaissances personnelles ne servent qu'à
  comprendre ; si une clause semble irrégulière mais que la règle n'est pas dans les textes
  fournis, mets-la dans not_verifiable au lieu de l'affirmer.
- Relève aussi les défauts de rédaction et de cohérence interne (parties non identifiées,
  champs vides, dates incompatibles, contradictions, mots de remplissage).
- contract_quote : citation EXACTE et courte du contrat (copiée mot pour mot).
Réponds en JSON :
{"findings":[{"title","category","contract_reference","contract_quote","problem","law_keys","severity"}],
 "not_verifiable":[{"title","contract_reference","reason"}]}
category ∈ legal_conflict | drafting_error | internal_inconsistency ; law_keys vide hors legal_conflict.
Rédige tout (titres compris) en français."""

SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {"type": "array", "maxItems": 40, "items": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "maxLength": 160},
                "category": {"enum": ["legal_conflict", "drafting_error", "internal_inconsistency"]},
                "contract_reference": {"type": "string", "maxLength": 40},
                "contract_quote": {"type": "string", "maxLength": 300},
                "problem": {"type": "string", "maxLength": 900},
                "law_keys": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                "severity": {"enum": ["high", "medium", "low"]},
            },
            "required": ["title", "category", "contract_reference", "contract_quote", "problem", "law_keys", "severity"],
            "additionalProperties": False}},
        "not_verifiable": {"type": "array", "maxItems": 10, "items": {
            "type": "object",
            "properties": {"title": {"type": "string", "maxLength": 160},
                           "contract_reference": {"type": "string", "maxLength": 40},
                           "reason": {"type": "string", "maxLength": 500}},
            "required": ["title", "contract_reference", "reason"],
            "additionalProperties": False}},
    },
    "required": ["findings", "not_verifiable"],
    "additionalProperties": False,
}


CLAUSE_TABLE_RULE = """
Méthode imposée : dans clause_review, une entrée par clause du contrat, dans l'ordre (toutes les
clauses, y compris l'en-tête et le préambule). Pour chacune : analysis = ce que dit la clause,
quelles règles des textes fournis la concernent (clés [A..]/[J..]) et la comparaison (chiffres compris) ;
puis issues = les irrégularités et défauts de cette clause (liste vide si elle est conforme).
Termine par whole_contract_issues : les problèmes qui naissent de la combinaison de plusieurs
clauses ou du contrat pris dans son ensemble.
Réponds en JSON : {"clause_review":[{"contract_reference","analysis","issues":[...]}],
"whole_contract_issues":[...], "not_verifiable":[...]} où chaque issue a la forme
{"title","category","contract_reference","contract_quote","problem","law_keys","severity"}."""


def table_schema(clause_count: int) -> dict:
    issue = SCHEMA["properties"]["findings"]["items"]
    return {
        "type": "object",
        "properties": {
            "clause_review": {"type": "array", "minItems": clause_count, "items": {
                "type": "object",
                "properties": {"contract_reference": {"type": "string", "maxLength": 40},
                               "analysis": {"type": "string", "maxLength": 1500},
                               "issues": {"type": "array", "maxItems": 6, "items": issue}},
                "required": ["contract_reference", "analysis", "issues"],
                "additionalProperties": False}},
            "whole_contract_issues": {"type": "array", "maxItems": 10, "items": issue},
            "not_verifiable": SCHEMA["properties"]["not_verifiable"],
        },
        "required": ["clause_review", "whole_contract_issues", "not_verifiable"],
        "additionalProperties": False,
    }


class Corpus:
    """Just enough of hunter.LawIndex for hunter.finalize (by_id lookup)."""

    def __init__(self, articles: list[hunter.Article]):
        self.articles = articles
        self.by_id = {a.chunk_id: a for a in articles}
        # Keys follow the real article numbers (A41 = Law 90-11 Art. 41) so citing never needs a lookup;
        # Journal officiel chunks get J1, J2...
        self.keys = {}
        for n, a in enumerate(articles, 1):
            number = re.fullmatch(r"المادة (\d+)", a.label)
            key = f"A{number.group(1)}" if number else f"J{n}"
            self.keys[key if key not in self.keys else f"J{n}"] = a.chunk_id


def law_text(corpus: Corpus, mode: str) -> str:
    blocks = []
    for key, chunk_id in corpus.keys.items():
        article = corpus.by_id[chunk_id]
        source = "Loi 90-11" if article.language == "ar" else (article.instrument or "Journal officiel 2026")
        body = article.text if mode == "original" else (article.card.get("translation_fr") or article.text)
        blocks.append(f"[{key}] {source} — {article.label}\n{body.strip()}")
    return "\n\n".join(blocks)


def resolve_keys(raw: list[str], corpus: Corpus) -> list[str]:
    """Accept [A41]/[Jn] keys, and fall back to article numbers ("المادة 18", "Art. 18", "Article 1er")."""
    by_label = {a.label: a.chunk_id for a in corpus.articles}
    ids = []
    for item in raw:
        item = item or ""
        match = re.search(r"\b[AJ]\d+\b", item)
        if match and match.group(0) in corpus.keys:
            ids.append(corpus.keys[match.group(0)])
        elif re.search(r"1er|premier|26-01|SNMG", item, re.I) and "Article 1er" in by_label:
            ids.append(by_label["Article 1er"])
        else:
            number = re.search(r"(?:art(?:icle)?\.?|المادة)\s*(\d+)", item, re.I) or re.search(r"(\d+)\D*$", item)
            if number and f"المادة {number.group(1)}" in by_label:
                ids.append(by_label[f"المادة {number.group(1)}"])
    return list(dict.fromkeys(ids))


def one_pass(client: LocalModelClient, law: str, contract: str, corpus: Corpus, max_tokens: int,
             clause_count: int = 0) -> dict:
    user = f"TEXTES DE LOI :\n{law}\n\nCONTRAT :\n{contract}"
    if clause_count:
        system = SYSTEM.rsplit("Réponds en JSON", 1)[0] + CLAUSE_TABLE_RULE + "\nRédige tout (titres compris) en français."
        table = hunter.ask_json(client, system, user, table_schema(clause_count), thinking=True, max_tokens=max_tokens)
        result = {"findings": [i for c in table["clause_review"] for i in c.get("issues", [])]
                  + table.get("whole_contract_issues", []),
                  "not_verifiable": table.get("not_verifiable", [])}
    else:
        result = hunter.ask_json(client, SYSTEM, user, SCHEMA, thinking=True, max_tokens=max_tokens)
    result["findings"] = [f for f in result.get("findings", []) if isinstance(f, dict) and f.get("title")]
    for finding in result["findings"]:
        for key in ("category", "contract_reference", "contract_quote", "problem"):
            finding[key] = finding.get(key) or ("legal_conflict" if key == "category" else "")
        finding.setdefault("severity", "medium")
        finding["raw_law_keys"] = list(finding.get("law_keys") or [])
        finding["article_ids"] = resolve_keys(finding.pop("law_keys", None) or [], corpus)
        finding["source"] = "fullread"
        reference = re.search(r"Article\s*0?(\d+)", finding.get("contract_reference") or "")
        if reference:
            finding["contract_reference"] = f"Article {int(reference.group(1)):02d}"
    hunter.log(f"pass: {sum(f['category'] == 'legal_conflict' for f in result['findings'])} legal, "
               f"{sum(f['category'] != 'legal_conflict' for f in result['findings'])} drafting, "
               f"{len(result['not_verifiable'])} not verifiable")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal_rag.fullread")
    parser.add_argument("contract")
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--law", choices=["applicable", "all", "original"], default="all",
                        help="applicable: French cards of applicable articles; all: French cards of every "
                             "chunk; original: source text as extracted (Arabic law + French JO)")
    parser.add_argument("--passes", type=int, default=1, help="independent full reads; findings are pooled")
    parser.add_argument("--effort", choices=["low", "medium", "high"], help="reasoning_effort (gpt-oss)")
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--clause-table", action="store_true",
                        help="force a verdict for every contract clause inside the single full read")
    parser.add_argument("--no-consolidate", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=3600)
    if args.effort:
        client.extra_payload = {"reasoning_effort": args.effort}
    actual = hunter.served_model(client)
    hunter.log(f"server {args.chat_url} serves: {actual}")
    started = time.time()
    articles = hunter.attach_cards(hunter.load_articles(Path(args.db)))
    if args.law == "applicable":
        articles = [a for a in articles if a.card.get("applies_to_employment_contracts")]
    corpus = Corpus(articles)
    law = law_text(corpus, args.law)
    clauses = split_contract_clauses(extract_text(args.contract))
    contract = "\n\n".join(f"### {c['reference']}\n{c['text']}" for c in clauses)
    hunter.log(f"law: {len(articles)} articles, {len(law)} chars; contract {len(contract)} chars")

    with ThreadPoolExecutor(max_workers=args.passes) as pool:
        results = list(pool.map(lambda _: one_pass(client, law, contract, corpus, args.max_tokens,
                                                    len(clauses) if args.clause_table else 0), range(args.passes)))
    raw = [f for r in results for f in r["findings"]]
    for finding in raw:  # record why the guardrails would drop a legal finding
        if finding["category"] == "legal_conflict":
            finding["guardrail"] = ("no valid law key" if not finding["article_ids"] else
                                    "quote not in contract" if not hunter.locate_quote(
                                        finding["contract_quote"], clauses, finding["contract_reference"]) else "ok")
    raw = [dict(f, article_ids=list(f["article_ids"])) for f in raw]
    findings = hunter.finalize([dict(f, article_ids=list(f["article_ids"])) for f in raw], corpus, clauses)
    dropped = len([f for f in raw if f["category"] == "legal_conflict"]) - len(
        [f for f in findings if f["category"] == "legal_conflict"])
    hunter.log(f"guardrails: {len(raw)} raw -> {len(findings)} kept ({dropped} legal dropped or merged)")
    if not args.no_consolidate:
        findings = (hunter.consolidate(client, [f for f in findings if f["category"] == "legal_conflict"])
                    + hunter.consolidate(client, [f for f in findings if f["category"] != "legal_conflict"]))
    not_verifiable = []
    for item in (n for r in results for n in r.get("not_verifiable", []) if isinstance(n, dict) and n.get("title")):
        if not any(hunter.similar(item["title"], m["title"]) for m in not_verifiable):
            not_verifiable.append(item)
    report = {"contract": str(args.contract), "model": args.chat_model, "served_model": actual,
              "method": f"fullread law={args.law} passes={args.passes} effort={args.effort} clause_table={args.clause_table}",
              "seconds": round(time.time() - started), "findings": findings,
              "to_review": [], "not_assessed": not_verifiable, "rejected": [],
              "raw_findings": raw}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output).with_suffix(".md").write_text(hunter.render_markdown(report), encoding="utf-8")
    hunter.log(f"done in {report['seconds']}s: {len(findings)} findings -> {args.output}")


if __name__ == "__main__":
    main()
