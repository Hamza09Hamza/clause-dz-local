"""Fast, local audit path used by the browser interface.

The browser workflow deliberately avoids loading an embedding model next to Clef.
It reuses cached article cards for known source files and falls back to a compact
lexical ranker for newly uploaded laws.  Clef performs one French decision for
each shortlisted clause/article pair; Python produces the final wording.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import hunter
from .chunking import chunk_pages, split_contract_clauses
from .clef_audit import (
    GUIDED_THRESHOLD,
    PRIORITY_THRESHOLD,
    REVIEW_THRESHOLD,
    ClefClient,
    _deduplicate,
    clef_findings,
    deterministic_drafting_findings,
    deterministic_legal_findings,
)
from .extract import extract_text
from .store import source_id_for


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du",
    "en", "et", "est", "la", "le", "les", "ou", "par", "pour", "sur",
    "un", "une", "d", "l", "lequel", "elle", "il", "sont", "être",
}


def _fold(value: str) -> str:
    return "".join(
        character for character in unicodedata.normalize("NFKD", value.lower())
        if not unicodedata.combining(character)
    )


def _tokens(value: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(_fold(value)) if len(token) > 2 and token not in STOPWORDS]


def _language(text: str) -> str:
    letters = [character for character in text if character.isalpha()]
    if letters and sum("؀" <= character <= "ۿ" for character in letters) / len(letters) > 0.45:
        return "ar"
    return "fr"


class LexicalLawIndex:
    """Small BM25-like index with the interface expected by ``clef_audit``."""

    def __init__(self, articles: Iterable[hunter.Article]):
        all_articles = list(articles)
        self.articles = [
            article for article in all_articles
            if article.card.get("applies_to_employment_contracts", True) and len(article.text) > 40
        ]
        self.by_id = {article.chunk_id: article for article in all_articles}
        self.by_label = {article.label: article for article in all_articles}
        self._terms: dict[str, Counter[str]] = {}
        document_frequency: Counter[str] = Counter()
        for article in self.articles:
            terms = Counter(_tokens(hunter.card_text(article)))
            self._terms[article.chunk_id] = terms
            document_frequency.update(terms.keys())
        count = max(1, len(self.articles))
        self._idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.general = [
            article for article in self.articles
            if re.search(r"clause.{0,60}(nulle|sans effet)", article.card.get("rule_summary", ""), re.I)
        ]

    def search(self, query: str, k: int) -> list[hunter.Article]:
        query_terms = Counter(_tokens(query))
        scored: list[tuple[float, hunter.Article]] = []
        for article in self.articles:
            terms = self._terms[article.chunk_id]
            score = sum(
                self._idf.get(term, 0.0) * min(3, terms.get(term, 0)) * (1 + math.log1p(weight))
                for term, weight in query_terms.items()
            )
            label = _fold(article.label)
            if label and label in _fold(query):
                score += 1.5
            scored.append((score, article))
        top = [article for _, article in sorted(scored, key=lambda item: item[0], reverse=True)[:k]]
        return top + [article for article in self.general if article not in top]


def load_law_articles(paths: list[Path], db: Path) -> list[hunter.Article]:
    """Load only the supplied laws, reusing the verified OCR/cards when hashes match."""
    cards_path = db.parent / "cards.json"
    cards = json.loads(cards_path.read_text(encoding="utf-8")) if cards_path.exists() else {}
    known: dict[str, list[hunter.Article]] = {}
    if db.exists():
        with sqlite3.connect(db) as connection:
            rows = connection.execute(
                """SELECT c.source_id, c.id, s.title, s.language, c.article,
                          c.page_start, c.text
                   FROM chunks c JOIN sources s ON s.id = c.source_id
                   ORDER BY s.title, c.ordinal"""
            ).fetchall()
        for source_id, chunk_id, source, language, label, page, text in rows:
            article = hunter.Article(
                chunk_id=chunk_id,
                source=source,
                language=language,
                label=label or "non étiqueté",
                page=page,
                text=text,
                card=cards.get(chunk_id, {}),
            )
            known.setdefault(source_id, []).append(article)

    articles: list[hunter.Article] = []
    for path in paths:
        source_id = source_id_for(path)
        if source_id in known:
            articles.extend(known[source_id])
            continue
        pages = extract_text(path)
        language = _language("\n".join(page.text for page in pages[:3]))
        for chunk in chunk_pages(source_id, pages):
            articles.append(hunter.Article(
                chunk_id=chunk.id,
                source=path.name,
                language=language,
                label=chunk.article or "non étiqueté",
                page=chunk.page_start,
                text=chunk.text,
                card={},
            ))
    if not articles:
        raise ValueError("Aucun article de loi n’a pu être extrait des fichiers fournis.")
    return articles


def audit_documents(
    law_paths: list[Path],
    contract_path: Path,
    *,
    db: Path = Path(".legal-rag/legal.db"),
    clef_url: str = "http://127.0.0.1:8082",
    top_k: int = 1,
) -> dict[str, Any]:
    started = time.monotonic()
    articles = load_law_articles(law_paths, db)
    index = LexicalLawIndex(articles)
    clauses = split_contract_clauses(extract_text(contract_path))
    if not clauses:
        raise ValueError("Aucune clause n’a pu être extraite du contrat.")

    deterministic = deterministic_legal_findings(clauses, index)
    semantic, metrics = clef_findings(
        clauses,
        index,
        ClefClient(clef_url),
        top_k=top_k,
        progress=False,
        languages=("fr",),
    )
    legal = _deduplicate(deterministic + semantic)
    drafting = deterministic_drafting_findings(clauses)
    law_names = [path.name for path in law_paths]
    has_data_law = any("18-07" in name for name in law_names)
    not_assessed = []
    if not has_data_law and any(clause["reference"] == "Article 21" for clause in clauses):
        not_assessed.append("Article 21 (données personnelles) : la loi 18-07 n’est pas présente dans les textes fournis.")
    report = {
        "contract": contract_path.name,
        "corpus": law_names,
        "mode": "fast-local",
        "model": "Clef-Flash Q4_K_M",
        "policy": {
            "priority": PRIORITY_THRESHOLD,
            "review": REVIEW_THRESHOLD,
            "guided": GUIDED_THRESHOLD,
        },
        "seconds": round(time.monotonic() - started, 2),
        "metrics": {
            **metrics,
            "clauses": len(clauses),
            "law_articles": len(index.articles),
        },
        "legal_findings": legal,
        "drafting_findings": drafting,
        "not_assessed": not_assessed,
        "disclaimer": "Analyse limitée aux textes fournis. Outil d’aide à la revue, pas un avis juridique définitif.",
    }
    report["findings"] = legal + drafting
    return report
