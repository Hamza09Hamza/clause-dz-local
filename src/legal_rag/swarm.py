"""Swarm audit: many small, independent (clause x article) checks run in parallel.

Stage 1  every contract clause is paired with every applicable article (or the top-K retrieved
         ones) and a small model answers "does this clause violate this article?" without thinking.
Stage 2  each pair flagged in stage 1 is asked again with thinking on; only agreement survives.
Then     findings are located in the contract (verbatim), deduplicated, and written in the same
         report format as hunter.py. The report also records the swarm's own numbers (pairs,
         flags per stage, seconds) so cost can be projected when laws are added.

Usage:
  python -m legal_rag.swarm CONTRACT --chat-url URL --chat-model NAME [--top-k 0] [--workers 96]
      [--stage2 thinking|none] [--judge-url URL --judge-model NAME] --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hunter
from .chunking import split_contract_clauses
from .extract import extract_text
from .local_models import LocalModelClient

SYSTEM = """Tu es juriste en droit du travail algérien. On te donne UNE clause d'un contrat de
travail et UN article de loi. La clause viole-t-elle cet article (elle le contredit, dépasse sa
limite, réduit le droit qu'il accorde, ou donne à l'employeur ce que l'article interdit) ?
Si l'article ne concerne pas la clause, ou si la clause le respecte, la réponse est non.
Réponds en JSON : {"explanation": "...", "violation": true|false, "title": "...", "quote": "..."}
title : le défaut en une courte phrase (vide si pas de violation) ; quote : la phrase exacte de la
clause qui pose problème, recopiée mot pour mot (vide si pas de violation). Rédige en français."""

SCHEMA = {"type": "object",
          "properties": {"explanation": {"type": "string", "maxLength": 500}, "violation": {"type": "boolean"},
                         "title": {"type": "string", "maxLength": 140}, "quote": {"type": "string", "maxLength": 300}},
          "required": ["explanation", "violation", "title", "quote"], "additionalProperties": False}


def pair_prompt(clause: dict, article: hunter.Article) -> str:
    # Clause first: the 156 pairs of one clause share a long prefix, so the server's prefix cache pays off.
    card = article.card
    law = "Loi 90-11" if article.language == "ar" else "Décret 26-01"
    return (f"CLAUSE DU CONTRAT ({clause['reference']}) :\n{clause['text']}\n\n"
            f"ARTICLE DE LOI : {article.label} ({law})\n{card.get('translation_fr') or article.text}\n"
            f"Règle : {card.get('rule_summary', '')}")


def judge_pair(client: LocalModelClient, clause: dict, article: hunter.Article, thinking: bool) -> dict | None:
    try:
        answer = hunter.ask_json(client, SYSTEM, pair_prompt(clause, article), SCHEMA, thinking=thinking,
                                 max_tokens=3000 if thinking else 600)
    except Exception as exc:  # a failed call is not a verdict
        return {"error": str(exc)[:160]}
    return answer


def run_stage(client: LocalModelClient, pairs: list, thinking: bool, workers: int, label: str) -> list[dict]:
    started, done = time.time(), [0]

    def one(pair):
        result = judge_pair(client, pair[0], pair[1], thinking)
        done[0] += 1
        if done[0] % 250 == 0:
            hunter.log(f"{label}: {done[0]}/{len(pairs)} pairs, {done[0] / (time.time() - started):.1f} pairs/s")
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, pairs))
    errors = sum("error" in (r or {}) for r in results)
    hunter.log(f"{label}: {len(pairs)} pairs in {time.time() - started:.0f}s, {errors} errors")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal_rag.swarm")
    parser.add_argument("contract")
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8081")
    parser.add_argument("--top-k", type=int, default=0, help="0 = every applicable article for every clause")
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--stage2", choices=["thinking", "none"], default="thinking")
    parser.add_argument("--judge-url", help="optional stronger model that re-judges the stage-2 survivors")
    parser.add_argument("--judge-model")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=3600)
    actual = hunter.served_model(client)
    hunter.log(f"worker {args.chat_url} serves: {actual}")
    started = time.time()
    articles = hunter.attach_cards(hunter.load_articles(Path(args.db)))
    index = hunter.LawIndex(LocalModelClient(embedding_url=args.embedding_url), articles) if args.top_k else None
    applicable = [a for a in articles if a.card.get("applies_to_employment_contracts")]
    clauses = split_contract_clauses(extract_text(args.contract))

    pairs = []
    for clause in clauses:
        chosen = index.search(clause["text"], args.top_k) if index else applicable
        pairs += [(clause, article) for article in chosen]
    hunter.log(f"{len(clauses)} clauses x {len(applicable)} applicable articles -> {len(pairs)} pairs")

    stage1 = run_stage(client, pairs, False, args.workers, "stage1 (no thinking)")
    flagged = [(p, r) for p, r in zip(pairs, stage1) if r and r.get("violation") is True]
    hunter.log(f"stage1 flagged {len(flagged)}/{len(pairs)} pairs")

    survivors = flagged
    stage2_stats = None
    second: list = [None] * len(flagged)
    if args.stage2 == "thinking" and flagged:
        second = run_stage(client, [p for p, _ in flagged], True, args.workers, "stage2 (thinking)")
        survivors = [(p, r2) for (p, r1), r2 in zip(flagged, second)
                     if r2 and r2.get("violation") is True and (r2.get("title") or r1.get("title"))]
        stage2_stats = len(survivors)
        hunter.log(f"stage2 confirmed {len(survivors)}/{len(flagged)}")

    # Every pair the swarm flagged, with both answers, for the parent model (parent.py) to review.
    pair_results = [{"clause": p[0]["reference"], "article_id": p[1].chunk_id, "article": p[1].label,
                     "stage1": r1, "stage2": r2, "confirmed": bool(r2 and r2.get("violation") is True)}
                    for (p, r1), r2 in zip(flagged, second)]
    judge_stats = None
    if args.judge_url and survivors:
        judge = LocalModelClient(chat_url=args.judge_url, chat_model=args.judge_model or args.chat_model, timeout_seconds=3600)
        verdicts = run_stage(judge, [p for p, _ in survivors], True, min(args.workers, 16), "judge")
        survivors = [(p, r) for (p, _), r in zip(survivors, verdicts) if r and r.get("violation") is True]
        judge_stats = len(survivors)
        hunter.log(f"judge confirmed {len(survivors)}")

    candidates = []
    for (clause, article), answer in survivors:
        quote = hunter.normalize_space(answer.get("quote") or "")
        candidates.append({
            "title": answer.get("title") or f"Non-conformité à {article.label}",
            "category": "legal_conflict", "contract_reference": clause["reference"], "contract_quote": quote,
            "problem": answer.get("explanation", ""), "severity": "medium", "article_ids": [article.chunk_id],
            "source": "swarm",
        })

    class Corpus:
        by_id = {a.chunk_id: a for a in articles}

    # Dedupe: the same defect is usually flagged against several neighbouring articles.
    findings = hunter.finalize(candidates, Corpus, clauses)
    legal_findings = hunter.consolidate(client, findings) if len(findings) > 1 else findings
    report = {"contract": str(args.contract), "model": args.chat_model, "served_model": actual,
              "method": f"swarm top_k={args.top_k} stage2={args.stage2} judge={args.judge_url or 'none'}",
              "seconds": round(time.time() - started),
              "swarm": {"clauses": len(clauses), "articles": len(applicable), "pairs": len(pairs),
                        "stage1_flagged": len(flagged), "stage2_confirmed": stage2_stats,
                        "judge_confirmed": judge_stats, "candidates": len(candidates),
                        "findings_after_dedupe": len(findings), "findings_final": len(legal_findings)},
              "pair_results": pair_results,
              "findings": legal_findings, "to_review": [], "not_assessed": [], "rejected": []}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output).with_suffix(".md").write_text(hunter.render_markdown(report), encoding="utf-8")
    hunter.log(f"done in {report['seconds']}s: {len(legal_findings)} findings -> {args.output}  {report['swarm']}")


if __name__ == "__main__":
    main()
