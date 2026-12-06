#!/usr/bin/env python3
"""Retrieval benchmark: does the clause retrieve an article that grounds its defect?

For every reference defect (both gold files) the query is the defective clause; a hit
means one acceptable article is in the retrieved set. The always-attached meta-rules
(Arts. 135-137) are excluded so they cannot score hits for free.
Compares: embeddings top-k, hunter's clause+sentence retrieval, and reranking with
Qwen3-Reranker (served by llama.cpp --reranking on :8082).
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legal_rag import hunter  # noqa: E402
from legal_rag.chunking import split_contract_clauses  # noqa: E402
from legal_rag.extract import extract_text  # noqa: E402
from legal_rag.local_models import LocalModelClient  # noqa: E402

CLAUSE_OF = {
    "eval/gold_cdd.json": {"L1_snmg": "Article 05", "L2_probation": "Article 02", "L3_cdd_term_reason": "Article 02",
                           "L4_leave_cap": "Article 07", "L5_settlement_withheld": "Article 12",
                           "L6_termination_any_time": "Article 02", "L7_minimum_service": "Article 04",
                           "L8_employer_decisions": "Article 22", "L9_availability": "Article 09"},
    "eval/gold_cdi.json": {"P1_weekly_48h": "Article 03", "P2_daily_13h": "Article 03", "P3_snmg": "Article 05",
                           "P4_leave_18": "Article 08", "P5_leave_waiver": "Article 08", "P6_weekly_rest": "Article 04",
                           "P7_unpaid_probation": "Article 02", "P8_salary_retention": "Article 06",
                           "P9_strike": "Article 10", "P10_dismissal_any_fault": "Article 11"},
}
META = {"المادة 135", "المادة 136", "المادة 137"}


def rerank(query: str, articles: list, top: int) -> list:
    body = json.dumps({"query": query[:1500], "documents": [hunter.card_text(a)[:1500] for a in articles]}).encode()
    request = urllib.request.Request("http://127.0.0.1:8082/v1/rerank", data=body,
                                     headers={"Content-Type": "application/json"})
    results = json.loads(urllib.request.urlopen(request, timeout=300).read())["results"]
    order = sorted(results, key=lambda r: -r["relevance_score"])
    return [articles[r["index"]] for r in order[:top]]


def main() -> None:
    client = LocalModelClient()
    index = hunter.LawIndex(client, hunter.attach_cards(hunter.load_articles(Path(".legal-rag/legal.db"))))
    index.general = []  # measure retrieval alone
    pool = [a for a in index.articles if a.label not in META]
    methods = {"embed@8": [], "embed@16": [], "hunter(k=8,+sent)": [], "rerank@8 (of 40)": [], "rerank@16 (of 40)": [],
               "hunter+rerank@12": []}
    for gold_path, mapping in CLAUSE_OF.items():
        gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
        clauses = {c["reference"]: c["text"] for c in split_contract_clauses(extract_text(gold["contract"]))}
        for item in gold["legal"]:
            wanted = set(item["articles"]) - META
            if not wanted:
                continue
            query = clauses[mapping[item["id"]]]
            vector = client.embed([query[:2000]])[0]
            ranked = [a for a in index._rank(vector) if a.label not in META]
            candidates = ranked[:40]
            sets = {
                "embed@8": ranked[:8], "embed@16": ranked[:16],
                "hunter(k=8,+sent)": [a for a in index.search(query, 8) if a.label not in META],
                "rerank@8 (of 40)": rerank(query, candidates, 8),
                "rerank@16 (of 40)": rerank(query, candidates, 16),
            }
            sets["hunter+rerank@12"] = rerank(query, sets["hunter(k=8,+sent)"] + [a for a in candidates if a not in sets["hunter(k=8,+sent)"]][:20], 12)
            for name, found in sets.items():
                hit = bool({a.label for a in found} & wanted)
                methods[name].append((item["id"], hit))
    for name, rows in methods.items():
        hits = sum(h for _, h in rows)
        misses = [i for i, h in rows if not h]
        print(f"{name:<20} recall {hits}/{len(rows)}   misses: {misses}")


if __name__ == "__main__":
    main()
