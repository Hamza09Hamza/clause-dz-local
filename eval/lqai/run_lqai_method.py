#!/usr/bin/env python3
"""Reproduce LQ.AI's playbook executor (retrieve -> classify) against our model servers.

Faithful to LQ.AI v0.x `api/app/playbooks/nodes.py`: lexical retrieval of the top-4
contract chunks per position from `detection_keywords`, the verbatim classifier
system prompt and user-message layout, one structured call per position. Verdicts
`deviates` / `missing` become findings in our report format so eval/score_audit.py
can score them; `law_articles` (our addition to the playbook) supplies the legal basis.

Usage: run_lqai_method.py CONTRACT PLAYBOOK --chat-url URL --chat-model NAME --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from legal_rag.chunking import split_contract_clauses  # noqa: E402
from legal_rag.extract import extract_text  # noqa: E402
from legal_rag.local_models import LocalModelClient  # noqa: E402

RETRIEVAL_TOP_K = 4

# Verbatim from LQ.AI api/app/playbooks/nodes.py (_CLASSIFY_SYSTEM_PROMPT).
CLASSIFY_SYSTEM_PROMPT = """\
You are a Contract Review Classifier for a legal AI assistant.

You will be given:
* The org's STANDARD POSITION on a contract issue (the preferred clause).
* A ranked list of FALLBACK TIERS — acceptable alternatives to the standard.
* The actual CONTRACT EXCERPT to evaluate.

Your job: determine how the contract excerpt compares to the standard
+ fallbacks. Output STRICTLY VALID JSON in this exact shape:

  {"verdict": "matches_standard" | "matches_fallback" | "deviates" | "missing",
   "confidence": "high" | "medium" | "low",
   "matched_fallback_rank": <int|null>,
   "matched_text": "<verbatim quote of the contract clause your verdict references, or empty if missing>",
   "cited_chunk_indices": [<int>, ...],
   "justification": "<one or two sentences explaining your verdict>"}

Verdict meanings:

* "matches_standard" — the contract's clause is materially equivalent
  to the standard position (same legal effect; wording may differ).
* "matches_fallback" — the contract's clause matches one of the
  fallback tiers. Populate ``matched_fallback_rank`` with the matched
  tier's rank (1 = preferred fallback; higher numbers = weaker).
* "deviates" — the contract addresses the issue but the clause is
  worse than every listed fallback. The redliner will draft a
  suggested edit using the position's redline_strategy.
* "missing" — the contract does NOT address the issue at all. Leave
  ``matched_text`` empty.

Confidence meanings:

* "high" — the verdict is unambiguous; another careful reader would
  reach the same conclusion.
* "medium" — the verdict is supported but reasonable readers might
  disagree.
* "low" — the source evidence is thin or ambiguous; flag for human
  review.

The ``cited_chunk_indices`` field is a list of the 0-based indices of
the chunks (in the order they were presented below) whose content
supports your verdict. Always include at least one index for
non-``missing`` verdicts.

Bias toward "low" confidence and toward ``missing`` on uncertainty.
False positives — calling a missing position "matches" — do more
damage in contract review than false negatives.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"enum": ["matches_standard", "matches_fallback", "deviates", "missing"]},
        "confidence": {"enum": ["high", "medium", "low"]},
        "matched_fallback_rank": {"type": ["integer", "null"]},
        "matched_text": {"type": "string"},
        "cited_chunk_indices": {"type": "array", "items": {"type": "integer"}},
        "justification": {"type": "string"},
    },
    "required": ["verdict", "confidence", "matched_fallback_rank", "matched_text",
                 "cited_chunk_indices", "justification"],
    "additionalProperties": False,
}


def retrieve(chunks: list[dict], keywords: list[str]) -> list[dict]:
    """Stand-in for Postgres websearch_to_tsquery ranking: keyword hit counts."""
    scored = []
    for chunk in chunks:
        text = chunk["text"].lower()
        hits = sum(len(re.findall(re.escape(k.lower()), text)) for k in keywords)
        if hits:
            scored.append((hits, chunk))
    scored.sort(key=lambda item: -item[0])
    return [c for _, c in scored[:RETRIEVAL_TOP_K]] or chunks[:RETRIEVAL_TOP_K]


def user_message(position: dict, chunks: list[dict]) -> str:
    fallback_lines = [f"Tier {t.get('rank')} — {t.get('description') or ''}\nLanguage:\n{t.get('language') or ''}"
                      for t in position.get("fallback_tiers") or []]
    chunk_blocks = [f"[CHUNK {i}]\n{c['text']}" for i, c in enumerate(chunks)]
    return (f"ISSUE: {position['issue']}\n\nSTANDARD POSITION:\n{position['standard_language']}\n\n"
            "FALLBACK TIERS:\n" + ("\n\n".join(fallback_lines) if fallback_lines else "(none specified)")
            + "\n\nCONTRACT EXCERPT:\n" + ("\n\n".join(chunk_blocks) if chunk_blocks else "(no chunks retrieved)"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("contract")
    parser.add_argument("playbook")
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    started = time.time()
    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.chat_model, timeout_seconds=1800)
    playbook = json.loads(Path(args.playbook).read_text(encoding="utf-8"))
    clauses = split_contract_clauses(extract_text(args.contract))
    labels = {}
    for chunk_id, label, title, page, text in sqlite3.connect(args.db).execute(
            "SELECT c.id, c.article, s.title, c.page_start, c.text FROM chunks c JOIN sources s ON s.id=c.source_id"):
        if label and (label not in labels or "minimum garanti" in text):
            labels[label] = {"chunk_id": chunk_id, "article": label, "source": title, "page": page, "quote": text[:500]}

    def classify(position: dict) -> dict:
        chunks = retrieve(clauses, position.get("detection_keywords", []))
        answer, _ = client.chat(system=CLASSIFY_SYSTEM_PROMPT, user=user_message(position, chunks),
                                thinking=False, temperature=0.2, max_tokens=1500, schema=SCHEMA)
        result = json.loads(answer)
        result["issue"] = position["issue"]
        cited = [chunks[i] for i in result.get("cited_chunk_indices", []) if 0 <= i < len(chunks)]
        result["contract_reference"] = cited[0]["reference"] if cited else ""
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        verdicts = list(pool.map(classify, playbook["positions"]))

    findings = []
    for position, verdict in zip(playbook["positions"], verdicts):
        if verdict["verdict"] not in ("deviates", "missing"):
            continue
        findings.append({
            "title": position["issue"], "problem": verdict["justification"],
            "contract_reference": verdict["contract_reference"], "contract_quote": verdict["matched_text"],
            "category": "legal_conflict" if position["law_articles"] else "drafting_error",
            "severity": {"high": "high", "medium": "medium"}.get(verdict["confidence"], "low"),
            "legal_basis": [labels[a] for a in position["law_articles"] if a in labels],
            "lqai_verdict": verdict["verdict"], "lqai_confidence": verdict["confidence"],
        })
    report = {"contract": args.contract, "model": args.chat_model, "method": "LQ.AI playbook executor (reproduced)",
              "seconds": round(time.time() - started), "verdicts": verdicts, "findings": findings}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(findings)} deviations/missing out of {len(verdicts)} positions in {report['seconds']}s")


if __name__ == "__main__":
    main()
