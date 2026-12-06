#!/usr/bin/env python3
"""Build a closed-world benchmark payload from the three supplied documents."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from legal_rag.chunking import split_contract_clauses
from legal_rag.extract import extract_text


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / ".legal-rag" / "legal.db"
CONTRACT = ROOT / "context" / "cdd_directeur.txt"
OUTPUT = ROOT / "output" / "colab-benchmark-payload.json"


def main() -> None:
    clauses = split_contract_clauses(extract_text(CONTRACT))
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    # The complete supplied 90-11 scan is small enough for the extended context.
    law_rows = connection.execute(
        """
        SELECT c.id, c.article, c.page_start, c.page_end, c.text,
               s.title, s.language, s.publication_date
        FROM chunks c JOIN sources s ON s.id = c.source_id
        WHERE s.language = 'ar'
        ORDER BY c.ordinal
        """
    ).fetchall()

    # F2026001 is a whole Journal issue. RAG selects the decree 26-01 passage,
    # rather than spending context on unrelated appointments and regulations.
    decree_rows = connection.execute(
        """
        SELECT c.id, c.article, c.page_start, c.page_end, c.text,
               s.title, s.language, s.publication_date
        FROM chunks c JOIN sources s ON s.id = c.source_id
        WHERE s.language = 'fr' AND c.ordinal BETWEEN 20 AND 23
        ORDER BY c.ordinal
        """
    ).fetchall()

    sources = connection.execute(
        "SELECT title, path, language, publication_date FROM sources ORDER BY title"
    ).fetchall()
    payload = {
        "scope": {
            "rule": "Use only the three supplied files; do not use model memory as law.",
            "contract": CONTRACT.name,
            "legal_files": ["90-11.pdf", "F2026001.pdf"],
            "audit_date": "2026-10-04",
            "indexed_sources": [dict(row) for row in sources],
            "retrieval": {
                "law_90_11": "all indexed chunks selected",
                "journal_2026_01": "decree 26-01 passage on page 8 selected",
                "total_legal_chunks_scanned": connection.execute(
                    "SELECT count(*) FROM chunks"
                ).fetchone()[0],
                "selected_chunks": len(law_rows) + len(decree_rows),
            },
        },
        "contract": [
            {"reference": item["reference"], "text": item["text"]}
            for item in clauses
        ],
        "legal_evidence": [dict(row) for row in [*law_rows, *decree_rows]],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUTPUT} with {len(clauses)} contract sections and "
        f"{len(payload['legal_evidence'])} legal chunks"
    )


if __name__ == "__main__":
    main()
