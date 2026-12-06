"""Defect hunter: find contract clauses that fail the supplied law, with verified citations.

Pipeline
  0. Law cards (build once per corpus): every article gets a faithful French
     translation, a one-line normative summary and an applicability flag, so
     mid-size models reason in the contract's language while quoting the original.
  1. Candidates, three independent sources for recall:
       a. clause x retrieved-articles conflict checks (thinking on);
       b. a whole-contract pass for internal contradictions and drafting defects;
       c. a rules layer: the model extracts figures, code compares them with the law.
  2. Verification: each legal candidate is re-judged against its cited articles.
  3. Code checks: cited chunk ids must exist; contract quotes must be verbatim.

Run:  python -m legal_rag.hunter build-cards --chat-url ... --chat-model ...
      python -m legal_rag.hunter hunt CONTRACT --chat-url ... --output out.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chunking import split_contract_clauses
from .extract import extract_text
from .local_models import LocalModelClient, LocalModelError

CARDS_PATH = Path(".legal-rag/cards.json")
REJECTED: list[dict] = []  # candidates the verifier rejected, kept for error analysis
NOT_ASSESSED: list[dict] = []  # points whose legality depends on law outside the corpus
TO_REVIEW: list[dict] = []  # majority but not unanimous: probable issues for a lawyer to confirm
UNANIMOUS = False  # set by --unanimous: only unanimous verifier votes become findings
CARD_VECTORS_PATH = Path(".legal-rag/card_vectors.json")


# --------------------------------------------------------------------------- utils

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def parse_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def ask_json(client: LocalModelClient, system: str, user: str, schema: dict, *,
             thinking: bool, max_tokens: int) -> dict:
    """Reason freely, then parse JSON; fall back to a constrained re-format call.

    Without thinking the schema is enforced by the server's grammar directly; with
    thinking the grammar would constrain the reasoning too, so JSON is parsed after.
    """
    answer, reasoning = "", ""
    required = schema.get("required", [])
    try:
        answer, reasoning = client.chat(system=system, user=user, thinking=thinking,
                                        temperature=0.6 if thinking else 0.2, max_tokens=max_tokens,
                                        schema=None if thinking else schema)
        parsed = parse_json(answer)
        if not isinstance(parsed, dict) or any(key not in parsed for key in required):
            raise json.JSONDecodeError("missing required keys", answer, 0)
        return parsed
    except (json.JSONDecodeError, LocalModelError) as exc:
        if isinstance(exc, LocalModelError) and "HTTP" in str(exc) and "400" not in str(exc):
            raise
        source = answer or reasoning[-6000:]
        if not source:
            raise
        fixed, _ = client.chat(
            system="Convert the draft into JSON that matches the schema exactly. Keep its content; do not add findings.",
            user=f"SCHEMA:\n{json.dumps(schema, ensure_ascii=False)}\n\nDRAFT:\n{source}",
            thinking=False, temperature=0.0, max_tokens=4000, schema=schema,
        )
        return parse_json(fixed)


# --------------------------------------------------------------------------- law

@dataclass
class Article:
    chunk_id: str
    source: str
    language: str
    label: str
    page: int
    text: str
    instrument: str = ""
    card: dict = field(default_factory=dict)

    @property
    def display(self) -> str:
        return f"{self.label} — {self.instrument or self.source}"


INSTRUMENT_HEADING = re.compile(
    r"^(D[ée]cret|Arr[êe]t[ée]|D[ée]cision|Loi|Ordonnance|R[èe]glement)\b[^\n]{0,160}", re.M)


def load_articles(db: Path) -> list[Article]:
    connection = sqlite3.connect(db)
    rows = connection.execute(
        """SELECT c.id, s.title, s.language, c.article, c.page_start, c.text
           FROM chunks c JOIN sources s ON s.id = c.source_id ORDER BY s.title, c.ordinal"""
    ).fetchall()
    articles: list[Article] = []
    instrument_by_source: dict[str, str] = {}
    for chunk_id, source, language, label, page, text in rows:
        heading = INSTRUMENT_HEADING.findall(text)
        match = INSTRUMENT_HEADING.search(text)
        if heading and match:
            instrument_by_source[source] = normalize_space(match.group(0))[:160]
        articles.append(Article(chunk_id, source, language, label or "non étiqueté", page,
                                text, instrument_by_source.get(source, "") if language == "fr" else ""))
    return articles


CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "translation_fr": {"type": "string"},
        "rule_summary": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "applies_to_employment_contracts": {"type": "boolean"},
    },
    "required": ["translation_fr", "rule_summary", "topics", "applies_to_employment_contracts"],
    "additionalProperties": False,
}

CARD_SYSTEM = """Tu prépares une base juridique algérienne pour l'audit de contrats de travail.
Pour l'extrait fourni :
- translation_fr : traduction française fidèle et complète (si déjà en français, recopie-le en
  corrigeant seulement les coupures de lignes). Garde tous les chiffres, durées et montants.
- rule_summary : la règle normative en une phrase (qui, quoi, limite chiffrée, sanction).
- topics : 2 à 6 mots-clés français (ex. période d'essai, CDD, congé annuel, salaire minimum).
- applies_to_employment_contracts : true seulement si l'extrait pose une règle applicable à la
  relation de travail d'un salarié du secteur privé ou économique (contrat, salaire, durée du
  travail, congés, rupture, discipline, nullité des clauses, sanctions de l'employeur...).
  false pour : nominations, organisation d'une administration ou autorité, règlement
  intérieur d'un organisme public, budget, sommaire, en-têtes.
Réponds uniquement en JSON."""


def build_cards(client: LocalModelClient, articles: list[Article], workers: int) -> dict:
    cards: dict[str, dict] = json.loads(CARDS_PATH.read_text()) if CARDS_PATH.exists() else {}
    todo = [a for a in articles if a.chunk_id not in cards]
    log(f"cards: {len(cards)} cached, {len(todo)} to build")

    def one(article: Article) -> tuple[str, dict | None]:
        user = (f"SOURCE : {article.source}\nINSTRUMENT : {article.instrument or 'inconnu'}\n"
                f"ARTICLE : {article.label}\nTEXTE :\n{article.text}")
        try:
            card = ask_json(client, CARD_SYSTEM, user, CARD_SCHEMA, thinking=False, max_tokens=3000)
            card["model"] = client.chat_model
            return article.chunk_id, card
        except Exception as exc:  # keep going; a missing card is rebuilt next run
            log(f"card failed {article.chunk_id}: {exc}")
            return article.chunk_id, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (chunk_id, card) in enumerate(pool.map(one, todo), 1):
            if card:
                cards[chunk_id] = card
            if index % 20 == 0:
                CARDS_PATH.write_text(json.dumps(cards, ensure_ascii=False, indent=1))
                log(f"cards: {index}/{len(todo)}")
    CARDS_PATH.write_text(json.dumps(cards, ensure_ascii=False, indent=1))
    return cards


def attach_cards(articles: list[Article]) -> list[Article]:
    cards = json.loads(CARDS_PATH.read_text()) if CARDS_PATH.exists() else {}
    for article in articles:
        article.card = cards.get(article.chunk_id, {})
    return articles


def card_text(article: Article) -> str:
    card = article.card
    if not card:
        return article.text
    return f"{article.label}. {card.get('rule_summary', '')} {' ; '.join(card.get('topics', []))}. {card.get('translation_fr', '')}"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class LawIndex:
    def __init__(self, client: LocalModelClient, articles: list[Article]):
        self.articles = [a for a in articles if a.card.get("applies_to_employment_contracts", True)
                         and len(a.text) > 40]
        cache = json.loads(CARD_VECTORS_PATH.read_text()) if CARD_VECTORS_PATH.exists() else {}
        missing = [a for a in self.articles if a.chunk_id not in cache
                   or cache[a.chunk_id]["text"] != card_text(a)[:2000]]
        if missing:
            vectors = client.embed([card_text(a)[:2000] for a in missing], batch_size=16)
            for article, vector in zip(missing, vectors):
                cache[article.chunk_id] = {"text": card_text(article)[:2000], "vector": vector}
            CARD_VECTORS_PATH.write_text(json.dumps(cache))
        self.vectors = {a.chunk_id: cache[a.chunk_id]["vector"] for a in self.articles}
        self.client = client
        self.by_id = {a.chunk_id: a for a in articles}
        self.by_label = {a.label: a for a in articles}

        # Meta-rules (a contract clause contrary to / less favourable than the law is void)
        # apply to every clause, so they accompany every retrieval.
        self.general = [a for a in self.articles
                        if re.search(r"clause.{0,60}(nulle|sans effet)", a.card.get("rule_summary", ""), re.I)]

    def _rank(self, vector: list[float]) -> list[Article]:
        return sorted(self.articles, key=lambda a: cosine(vector, self.vectors[a.chunk_id]), reverse=True)

    def search(self, query: str, k: int, per_sentence: int = 3) -> list[Article]:
        """Top-k for the whole clause, plus the best articles for each sentence, so a
        clause mixing topics (probation + termination) gets law for every topic."""
        sentences = [x.strip() for x in re.split(r"(?<=[.;:])\s+|\n+", query) if len(x.strip()) > 40][:8]
        vectors = self.client.embed([query[:2000]] + sentences)
        top = self._rank(vectors[0])[:k]
        for vector in vectors[1:]:
            top += [a for a in self._rank(vector)[:per_sentence] if a not in top]
        return top[: k + 8] + [a for a in self.general if a not in top]


def article_block(article: Article) -> str:
    card = article.card
    parts = [f"[{article.chunk_id}] {article.display} (page {article.page})"]
    if card.get("translation_fr") and article.language != "fr":
        parts.append(f"Traduction : {card['translation_fr']}")
    if card.get("rule_summary"):
        parts.append(f"Règle : {card['rule_summary']}")
    parts.append(f"Texte original : {article.text.strip()}")
    return "\n".join(parts)


# --------------------------------------------------------------------------- candidates

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "maxLength": 140},
                    "contract_quote": {"type": "string", "maxLength": 260},
                    "problem": {"type": "string", "maxLength": 700},
                    "article_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                    "severity": {"enum": ["high", "medium", "low"]},
                },
                "required": ["title", "contract_quote", "problem", "article_ids", "severity"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

CLAUSE_SYSTEM = """Tu es un juriste expert en droit du travail algérien qui audite un contrat.
On te donne le CONTEXTE du contrat, UNE CLAUSE à contrôler et des ARTICLES de loi (traduction
française + texte original). Trouve chaque point où la clause :
- viole ou dépasse une limite chiffrée d'un article (durée, montant, nombre de jours...) ;
- réduit un droit que la loi accorde au salarié (une clause moins favorable est nulle) ;
- omet une mention que l'article impose pour ce type de contrat ;
- autorise l'employeur à faire ce que la loi interdit ou soumet à conditions.
Fais les calculs explicitement (ex. 2,5 jours × 12 mois). Compare les montants aux minima.
Ne signale rien de conforme, rien de simplement vague, et n'invente aucune règle absente des
articles fournis. Chaque constat cite 1 à 3 identifiants entre crochets (article_ids) et une
citation exacte et courte de la clause (contract_quote). Si aucune violation : {"findings": []}.
Réponds en JSON : {"findings":[{"title","contract_quote","problem","article_ids","severity"}]}
Rédige tout (titres compris) en français."""

CONTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "maxLength": 140},
                    "contract_reference": {"type": "string", "maxLength": 40},
                    "contract_quote": {"type": "string", "maxLength": 260},
                    "problem": {"type": "string", "maxLength": 600},
                    "category": {"enum": ["internal_contradiction", "drafting_error", "missing_information"]},
                },
                "required": ["title", "contract_reference", "contract_quote", "problem", "category"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

CONTRACT_SYSTEM = """Tu relis un contrat de travail comme un juriste minutieux avant signature.
Relève les défauts de rédaction et de cohérence INTERNE (pas la conformité légale) :
- parties non identifiées, champs vides ou en pointillés, noms de remplissage, genre incohérent ;
- dates, numéros, montants ou durées incompatibles entre eux (compare toutes les dates entre elles) ;
- phrases contradictoires dans la même clause, mot manquant, faute changeant le sens ;
- placeholder ou copier-coller d'un autre modèle (mot hors sujet pour le poste) ;
- informations indispensables absentes (lieu de travail, horaires, terme d'un CDD...).
Chaque constat : contract_reference (ex. "Article 13"), citation exacte courte, explication.
Réponds en JSON : {"findings":[{"title","contract_reference","contract_quote","problem","category"}]}
Rédige tout (titres compris) en français."""

FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "contract_type": {"enum": ["CDD", "CDI", "unknown"]},
        "cdd_end_date_or_duration": {"type": ["string", "null"]},
        "cdd_legal_reason": {"type": ["string", "null"]},
        "probation_months": {"type": ["number", "null"]},
        "probation_renewable": {"type": "boolean"},
        "base_salary_monthly_da": {"type": ["number", "null"]},
        "net_salary_monthly_da": {"type": ["number", "null"]},
        "leave_days_per_month": {"type": ["number", "null"]},
        "leave_cap_days_per_year": {"type": ["number", "null"]},
        "weekly_hours": {"type": ["number", "null"]},
        "quotes": {
            "type": "object",
            "properties": {k: {"type": ["string", "null"], "maxLength": 200} for k in
                           ("contract_type", "probation", "salary", "leave", "hours")},
            "required": ["contract_type", "probation", "salary", "leave", "hours"],
            "additionalProperties": False,
        },
    },
    "required": ["contract_type", "cdd_end_date_or_duration", "cdd_legal_reason", "probation_months",
                 "probation_renewable", "base_salary_monthly_da", "net_salary_monthly_da",
                 "leave_days_per_month", "leave_cap_days_per_year", "weekly_hours", "quotes"],
    "additionalProperties": False,
}

FACTS_SYSTEM = """Extrais les faits du contrat, sans interpréter. null si absent.
cdd_end_date_or_duration : date de fin ou durée du CDD écrite dans le contrat (null si aucune).
cdd_legal_reason : motif du recours au CDD (remplacement, saisonnier, travaux non renouvelables...),
null si aucun motif n'est écrit. Montants en dinars (nombre). quotes : citations exactes courtes.
Réponds en JSON."""


def contract_context(clauses: list[dict]) -> str:
    keep = [c for c in clauses if c["reference"] in ("Section 1", "Article 01", "Article 02", "Article 19")]
    text = "\n\n".join(f"{c['reference']}:\n{c['text']}" for c in keep)
    return text[:3500]


def clause_candidates(client: LocalModelClient, index: LawIndex, clauses: list[dict],
                      k: int, workers: int, thinking: bool, samples: int = 1) -> list[dict]:
    context = contract_context(clauses)

    def one(clause: dict) -> list[dict]:
        if len(clause["text"]) < 60:
            return []
        articles = index.search(clause["text"], k)
        user = (f"CONTEXTE DU CONTRAT :\n{context}\n\nCLAUSE À CONTRÔLER ({clause['reference']}) :\n"
                f"{clause['text']}\n\nARTICLES :\n\n" + "\n\n---\n\n".join(article_block(a) for a in articles))
        try:
            result = ask_json(client, CLAUSE_SYSTEM, user, FINDINGS_SCHEMA, thinking=thinking, max_tokens=7000)
        except Exception as exc:
            log(f"clause {clause['reference']} failed: {exc}")
            return []
        found = []
        for finding in result.get("findings", [])[:5]:
            finding["contract_reference"] = clause["reference"]
            finding["category"] = "legal_conflict"
            finding["source"] = "clause_check"
            finding["offered_ids"] = [a.chunk_id for a in articles]
            found.append(finding)
        log(f"clause {clause['reference']}: {len(found)} candidate(s)")
        return found

    # Self-consistency: each clause is checked `samples` times; candidates are pooled
    # (near-duplicates collapse in finalize) and the verifier filters the extra noise.
    jobs = [clause for clause in clauses for _ in range(samples)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pooled = [f for batch in pool.map(one, jobs) for f in batch]
    unique: list[dict] = []
    for finding in pooled:
        if not any(u["contract_reference"] == finding["contract_reference"] and similar(u["title"], finding["title"])
                   for u in unique):
            unique.append(finding)
    return unique


def contract_candidates(client: LocalModelClient, clauses: list[dict], thinking: bool, passes: int = 1) -> list[dict]:
    text = "\n\n".join(f"### {c['reference']}\n{c['text']}" for c in clauses)

    def one(_: int) -> list[dict]:
        for attempt in range(2):  # an empty answer usually means the reasoning ran out of budget
            try:
                found = ask_json(client, CONTRACT_SYSTEM, f"CONTRAT :\n{text}", CONTRACT_SCHEMA,
                                 thinking=thinking, max_tokens=14000).get("findings", [])
            except Exception as exc:
                log(f"contract review failed: {exc}")
                found = []
            if found:
                return found
        return []

    with ThreadPoolExecutor(max_workers=passes) as pool:
        pooled = [f for batch in pool.map(one, range(passes)) for f in batch]
    findings: list[dict] = []
    for finding in pooled:
        if not any(f.get("contract_reference") == finding.get("contract_reference") and similar(f["title"], finding["title"])
                   for f in findings):
            findings.append(finding)
    for finding in findings:
        finding["source"] = "contract_review"
        finding["severity"] = "medium" if finding.get("category") != "drafting_error" else "low"
    log(f"contract review: {len(findings)} candidate(s)")
    return findings


HOLISTIC_SYSTEM = """Tu es un avocat expert en droit du travail algérien. On te donne un contrat complet
et le RÉPERTOIRE des articles applicables (identifiant, article, règle résumée). Lis tout le
contrat d'un bloc, comme pour un avis avant signature, et liste chaque clause qui viole la loi,
réduit un droit du salarié, donne à l'employeur un pouvoir que la loi encadre, ou contredit la
hiérarchie des normes (le contrat ne peut pas soumettre le salarié à des règles moins
favorables que la loi). Pense aussi aux combinaisons entre clauses (type de contrat, durée,
essai, rupture, rémunération, congés, grève, temps de travail, fin de contrat et paiements dus).
Pour chaque constat : la clause (contract_reference), une citation exacte courte, l'explication,
et 1 à 3 identifiants du répertoire. Ne signale ni les défauts de rédaction ni ce qui est conforme.
Réponds en JSON : {"findings":[{"title","contract_reference","contract_quote","problem","article_ids","severity"}]}
Rédige tout (titres compris) en français."""

HOLISTIC_SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "maxItems": 15, "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "maxLength": 140},
            "contract_reference": {"type": "string", "maxLength": 40},
            "contract_quote": {"type": "string", "maxLength": 260},
            "problem": {"type": "string", "maxLength": 700},
            "article_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "severity": {"enum": ["high", "medium", "low"]},
        },
        "required": ["title", "contract_reference", "contract_quote", "problem", "article_ids", "severity"],
        "additionalProperties": False}}},
    "required": ["findings"],
    "additionalProperties": False,
}


def holistic_candidates(client: LocalModelClient, index: LawIndex, clauses: list[dict], thinking: bool) -> list[dict]:
    """Whole contract against a digest of every applicable article (how a lawyer reads)."""
    digest = "\n".join(f"[{a.chunk_id}] {a.label} : {a.card.get('rule_summary') or normalize_space(a.text)[:200]}"
                       for a in index.articles)
    text = "\n\n".join(f"### {c['reference']}\n{c['text']}" for c in clauses)
    try:
        result = ask_json(client, HOLISTIC_SYSTEM, f"CONTRAT :\n{text}\n\nRÉPERTOIRE :\n{digest}",
                          HOLISTIC_SCHEMA, thinking=thinking, max_tokens=12000)
    except Exception as exc:
        log(f"holistic pass failed: {exc}")
        return []
    findings = result.get("findings", [])
    for finding in findings:
        finding["category"] = "legal_conflict"
        finding["source"] = "holistic"
        reference = re.search(r"(Article|Section)\s*0?(\d+)", finding.get("contract_reference") or "")
        if reference:
            finding["contract_reference"] = f"{reference.group(1)} {int(reference.group(2)):02d}" if reference.group(1) == "Article" else f"Section {reference.group(2)}"
    log(f"holistic: {len(findings)} candidate(s)")
    return findings


SWEEP_SYSTEM = """Tu contrôles la conformité d'un contrat de travail à UN article de loi précis.
Cherche dans le contrat une clause EXISTANTE qui contredit cet article, en dépasse la limite,
réduit le droit qu'il accorde, ou permet à l'employeur ce que l'article interdit ou encadre.
Ne signale jamais une simple absence de mention (ces cas sont traités ailleurs) ni une obligation
que la loi impose à l'employeur en dehors du contrat. contract_reference doit être une clause du
contrat (ex. "Article 05"), jamais un article de loi. Si l'article ne concerne pas ce contrat ou si
le contrat le respecte, renvoie {"findings": []} — c'est le cas le plus fréquent.
Réponds en JSON : {"findings":[{"title","contract_reference","contract_quote","problem","severity"}]}
Rédige tout (titres compris) en français."""

SWEEP_SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "maxItems": 2, "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "maxLength": 140},
            "contract_reference": {"type": "string", "maxLength": 40},
            "contract_quote": {"type": "string", "maxLength": 260},
            "problem": {"type": "string", "maxLength": 600},
            "severity": {"enum": ["high", "medium", "low"]},
        },
        "required": ["title", "contract_reference", "contract_quote", "problem", "severity"],
        "additionalProperties": False}}},
    "required": ["findings"],
    "additionalProperties": False,
}


def sweep_candidates(client: LocalModelClient, index: LawIndex, clauses: list[dict], workers: int,
                     thinking: bool) -> list[dict]:
    """Law-first sweep: every applicable article is checked against the whole contract.

    The contract is the shared prompt prefix, so servers with prefix caching (vLLM)
    process it once for all articles."""
    text = "\n\n".join(f"### {c['reference']}\n{c['text']}" for c in clauses)
    articles = [a for a in index.articles if a.card]

    def one(article: Article) -> list[dict]:
        user = f"CONTRAT :\n{text}\n\nARTICLE À CONTRÔLER :\n{article_block(article)}"
        try:
            found = ask_json(client, SWEEP_SYSTEM, user, SWEEP_SCHEMA, thinking=thinking, max_tokens=4000).get("findings", [])
        except Exception as exc:
            log(f"sweep {article.label} failed: {exc}")
            return []
        for finding in found:
            finding["article_ids"] = [article.chunk_id]
            finding["category"] = "legal_conflict"
            finding["source"] = "sweep"
            reference = re.search(r"(Article|Section)\s*0?(\d+)", finding.get("contract_reference") or "")
            if reference and reference.group(1) == "Article":
                finding["contract_reference"] = f"Article {int(reference.group(2)):02d}"
        return found

    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = [f for batch in pool.map(one, articles) for f in batch]
    log(f"sweep: {len(found)} candidate(s) from {len(articles)} articles")
    return found


# Rules layer: generic Algerian labour-law parameters, each tied to the article that sets it.
def find_article(index: LawIndex, label: str, contains: str = "") -> Article | None:
    for article in index.by_id.values():
        if article.label == label and contains in article.text:
            return article
    return None


def rule_candidates(client: LocalModelClient, index: LawIndex, clauses: list[dict]) -> list[dict]:
    text = "\n\n".join(f"### {c['reference']}\n{c['text']}" for c in clauses)
    facts = ask_json(client, FACTS_SYSTEM, f"CONTRAT :\n{text}", FACTS_SCHEMA, thinking=False, max_tokens=2500)
    log(f"facts: {json.dumps({k: v for k, v in facts.items() if k != 'quotes'}, ensure_ascii=False)}")
    quotes = facts.get("quotes") or {}
    findings: list[dict] = []

    def add(title: str, problem: str, labels: list[tuple[str, str]], quote_key: str, severity: str = "high") -> None:
        ids = [a.chunk_id for label, contains in labels if (a := find_article(index, label, contains))]
        ids += [a.chunk_id for a in index.general if a.chunk_id not in ids][:1]
        if ids:
            findings.append({"title": title, "problem": problem, "article_ids": ids, "severity": severity,
                             "contract_quote": quotes.get(quote_key) or "", "category": "legal_conflict",
                             "source": "rules", "contract_reference": ""})

    snmg_article = next((a for a in index.by_id.values() if "minimum garanti" in a.text and "DA)" in a.text), None)
    snmg = None
    if snmg_article:
        match = re.search(r"\(([\d.\s]+)\s*DA\)", snmg_article.text)
        snmg = float(re.sub(r"[.\s]", "", match.group(1))) if match else None
    pays = [v for v in (facts.get("base_salary_monthly_da"), facts.get("net_salary_monthly_da")) if v]
    if snmg and pays and min(pays) < snmg:
        findings.append({"title": "Rémunération inférieure au SNMG",
                         "problem": f"Le contrat fixe {', '.join(f'{p:,.0f} DA' for p in pays)} par mois, en dessous du "
                                    f"salaire national minimum garanti de {snmg:,.0f} DA par mois.",
                         "article_ids": [snmg_article.chunk_id] + [a.chunk_id for a in
                                         [find_article(index, "المادة 87"), find_article(index, "المادة 149")] if a],
                         "severity": "high", "contract_quote": quotes.get("salary") or "",
                         "category": "legal_conflict", "source": "rules", "contract_reference": ""})
    months = facts.get("probation_months")
    if months and (months > 6 or facts.get("probation_renewable")):
        add("Période d'essai excédant le plafond légal",
            f"Période d'essai de {months:g} mois{' renouvelable' if facts.get('probation_renewable') else ''} : "
            "la loi la limite à 6 mois, 12 mois au plus pour les postes de haute qualification.",
            [("المادة 18", "")], "probation")
    per_month, cap = facts.get("leave_days_per_month"), facts.get("leave_cap_days_per_year")
    if (cap is not None and cap < 30) or (per_month is not None and per_month < 2.5):
        add("Congé annuel inférieur au minimum légal",
            f"Le contrat plafonne le congé à {cap:g} jours par an (acquisition {per_month or '?'} j/mois) alors que la loi "
            "accorde 2,5 jours par mois de travail, soit 30 jours calendaires pour une année complète : le plafond "
            "contractuel prive le salarié d'une partie du congé acquis ; une clause qui réduit un droit légal est nulle "
            "et toute renonciation au congé est sans effet.",
            [("المادة 41", ""), ("المادة 39", "")], "leave")
    if facts.get("contract_type") == "CDD" and (not facts.get("cdd_end_date_or_duration") or not facts.get("cdd_legal_reason")):
        missing = [m for m, v in (("durée/terme", facts.get("cdd_end_date_or_duration")),
                                  ("motif légal", facts.get("cdd_legal_reason"))) if not v]
        add("CDD sans " + " ni ".join(missing),
            "Un CDD n'est permis que dans les cas limitativement prévus et doit préciser sa durée et son motif ; "
            "à défaut il est réputé conclu pour une durée indéterminée.",
            [("المادة 12", ""), ("المادة 14", "")], "contract_type")
    hours = facts.get("weekly_hours")
    legal = find_article(index, "المادة 22")
    if hours and legal:
        match = re.search(r"\((\d+)\)", legal.text)
        if match and hours > int(match.group(1)):
            add("Durée hebdomadaire excédant la durée légale",
                f"{hours:g} heures par semaine dépassent la durée légale fixée par la loi.", [("المادة 22", "")], "hours")
    log(f"rules: {len(findings)} candidate(s)")
    return findings


# --------------------------------------------------------------------------- verification

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string", "maxLength": 700},
        "supporting_article_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "depends_on_law_outside_corpus": {"type": "boolean"},
        "irregularity_demonstrated": {"type": "boolean"},
    },
    "required": ["explanation", "supporting_article_ids", "depends_on_law_outside_corpus", "irregularity_demonstrated"],
    "additionalProperties": False,
}

VERIFY_SYSTEM = """Tu es le second relecteur, sceptique, d'un audit de contrat de travail algérien.
On te donne une clause, un constat d'irrégularité, les articles cités et les règles générales.
irregularity_demonstrated = true UNIQUEMENT si un article fourni régit directement le sujet de
la clause ET que la clause le contredit, dépasse sa limite, réduit le droit qu'il accorde, ou
omet une mention que l'article impose expressément au contrat.
Réponds false notamment si :
- l'article traite d'un autre sujet, d'un autre acteur (règlement intérieur, commission,
  administration) ou n'impose rien au contrat individuel ;
- le constat reproche une simple « absence de mention » que la loi n'exige pas dans le contrat ;
- la clause applique une obligation légale ordinaire (cotisations sociales retenues à la
  source, confidentialité, restitution des biens, formation, juridiction, discipline) ;
- le constat s'appuie sur une loi qui n'est pas dans les articles fournis.
depends_on_law_outside_corpus = true si la légalité de la clause relève d'un autre texte que
ceux fournis (sécurité sociale, fiscalité, protection des données, procédure civile...) : dans
ce cas irregularity_demonstrated = false.
Vérifie les chiffres par un calcul explicite. Rédige d'abord explanation, puis décide.
supporting_article_ids : les identifiants qui prouvent l'irrégularité.
Réponds en JSON : {"explanation", "supporting_article_ids", "depends_on_law_outside_corpus", "irregularity_demonstrated"}"""


def verify(client: LocalModelClient, index: LawIndex, clauses: list[dict], candidates: list[dict],
           workers: int, thinking: bool, votes: int = 1) -> list[dict]:
    clause_text = {c["reference"]: c["text"] for c in clauses}

    def one(finding: dict) -> dict | None:
        ids = [i for i in finding.get("article_ids", []) if i in index.by_id]
        if not ids:
            return None
        shown = ids + [a.chunk_id for a in index.general if a.chunk_id not in ids]
        clause = clause_text.get(finding.get("contract_reference", ""), finding.get("contract_quote", ""))
        user = (f"CLAUSE ({finding.get('contract_reference') or 'contrat'}) :\n{clause}\n\nCONSTAT : {finding['title']}\n"
                f"{finding['problem']}\n\nARTICLES CITÉS ET RÈGLES GÉNÉRALES :\n\n" + "\n\n---\n\n".join(article_block(index.by_id[i]) for i in shown))
        ballots = []
        for _ in range(votes):
            try:
                ballots.append(ask_json(client, VERIFY_SYSTEM, user, VERIFY_SCHEMA, thinking=thinking, max_tokens=5000))
            except Exception as exc:
                log(f"verify failed for {finding['title']}: {exc}")
        if not ballots:
            return None
        yes = [b for b in ballots if b.get("irregularity_demonstrated") is True]
        needed = len(ballots) if UNANIMOUS else len(ballots) // 2 + 1
        result = dict(yes[0] if yes else ballots[0])
        result["irregularity_demonstrated"] = len(yes) >= needed
        result["votes"] = f"{len(yes)}/{len(ballots)}"
        result["outside_corpus"] = sum(1 for b in ballots if b.get("depends_on_law_outside_corpus")) * 2 > len(ballots)
        finding["verification"] = result
        supporting = [i for i in result.get("supporting_article_ids", []) if i in index.by_id] or ids
        finding["article_ids"] = supporting
        return finding

    with ThreadPoolExecutor(max_workers=workers) as pool:
        judged = [f for f in pool.map(one, candidates) if f]
    verified = [f for f in judged if f["verification"].get("irregularity_demonstrated") is True]
    TO_REVIEW.extend({"contract_reference": f.get("contract_reference"), "title": f["title"], "problem": f["problem"],
                      "votes": f["verification"].get("votes"),
                      "legal_basis": [{"chunk_id": i, "article": index.by_id[i].label} for i in f.get("article_ids", [])]}
                     for f in judged if f["verification"].get("irregularity_demonstrated") is not True
                     and not f["verification"].get("outside_corpus")
                     and int(str(f["verification"].get("votes", "0/1")).split("/")[0] or 0) * 2
                     > int(str(f["verification"].get("votes", "0/1")).split("/")[1] or 1))
    NOT_ASSESSED.extend({"contract_reference": f.get("contract_reference"), "title": f["title"],
                         "reason": f["verification"].get("explanation")}
                        for f in judged if f["verification"].get("outside_corpus"))
    REJECTED.extend({"title": f["title"], "contract_reference": f.get("contract_reference"), "source": f.get("source"),
                     "problem": f["problem"], "reason": f["verification"].get("explanation")}
                    for f in judged if f["verification"].get("irregularity_demonstrated") is not True)
    log(f"verification: {len(verified)}/{len(candidates)} confirmed")
    return verified


def locate_quote(quote: str, clauses: list[dict], preferred: str) -> tuple[str, str] | None:
    quote = normalize_space(quote).strip(" .«»\"'…")
    if len(quote) < 6:
        return None
    ordered = sorted(clauses, key=lambda c: c["reference"] != preferred)
    for clause in ordered:
        flat = normalize_space(clause["text"])
        if quote in flat:
            return clause["reference"], quote
    # tolerate truncation: longest prefix of >= 25 chars that appears verbatim
    for clause in ordered:
        flat = normalize_space(clause["text"])
        for cut in range(len(quote), 24, -5):
            if quote[:cut] in flat:
                return clause["reference"], quote[:cut]
    return None


def similar(a: str, b: str) -> bool:
    words = lambda t: {w for w in re.findall(r"\w{4,}", t.lower())}
    left, right = words(a), words(b)
    return bool(left and right) and len(left & right) / len(left | right) >= 0.3


def finalize(findings: list[dict], index: LawIndex, clauses: list[dict]) -> list[dict]:
    final: list[dict] = []
    for finding in findings:
        located = locate_quote(finding.get("contract_quote") or "", clauses, finding.get("contract_reference") or "")
        if located:
            finding["contract_reference"], finding["contract_quote"] = located
        finding["quote_verified"] = bool(located)
        finding["legal_basis"] = [
            {"chunk_id": i, "article": index.by_id[i].label, "source": index.by_id[i].source,
             "page": index.by_id[i].page, "quote": index.by_id[i].text.strip()[:500]}
            for i in finding.pop("article_ids", []) if i in index.by_id
        ]
        if finding.get("category") == "legal_conflict" and not finding["legal_basis"]:
            continue
        # A legal finding must point at a real clause, proven by a verbatim quote.
        if finding.get("category") == "legal_conflict" and finding.get("source") != "rules" and not located:
            continue
        final.append(finding)
    # merge duplicates: same clause and an overlapping legal basis, or same clause + similar title
    merged: list[dict] = []
    for finding in sorted(final, key=lambda f: (f.get("source") != "rules", f.get("severity") != "high")):
        ids = {b["chunk_id"] for b in finding["legal_basis"]}
        primary = finding["legal_basis"][0]["chunk_id"] if finding["legal_basis"] else None
        duplicate = next((m for m in merged if m.get("contract_reference") == finding.get("contract_reference")
                          and ((primary and m["legal_basis"] and m["legal_basis"][0]["chunk_id"] == primary)
                               or similar(m["title"], finding["title"]))), None)
        if duplicate:
            duplicate.setdefault("also_found_by", []).append(finding.get("source"))
            continue
        merged.append(finding)
    return merged


# --------------------------------------------------------------------------- consolidation

GROUP_SCHEMA = {
    "type": "object",
    "properties": {"groups": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}},
    "required": ["groups"],
    "additionalProperties": False,
}

GROUP_SYSTEM = """On te donne une liste numérotée de constats d'audit d'un contrat. Plusieurs sources
ont pu signaler LE MÊME défaut (même problème juridique, formulé autrement, rattaché à un autre
article de loi ou à une autre partie du contrat, ex. « CDD sans motif » sous l'en-tête et sous
l'article 02). Regroupe les numéros qui décrivent le même défaut. Ne regroupe pas deux
problèmes différents de la même clause (ex. durée d'essai excessive ≠ CDD sans motif).
Chaque numéro apparaît dans exactement un groupe (un groupe peut n'avoir qu'un élément).
Réponds en JSON : {"groups": [[0, 3], [1], [2, 4, 5], ...]}"""


def consolidate(client: LocalModelClient, findings: list[dict]) -> list[dict]:
    """Merge findings that describe the same defect; never drops a finding."""
    if len(findings) < 2:
        return findings
    listing = "\n".join(
        f"{i}. [{f.get('contract_reference') or '—'}] {f['title']} — {normalize_space(f['problem'])[:220]} "
        f"(articles : {', '.join(b['article'] for b in f.get('legal_basis', [])) or '—'})"
        for i, f in enumerate(findings))
    try:
        groups = ask_json(client, GROUP_SYSTEM, listing, GROUP_SCHEMA, thinking=True, max_tokens=8000)["groups"]
    except Exception as exc:
        log(f"consolidation failed, keeping findings as is: {exc}")
        return findings
    seen: set[int] = set()
    merged: list[dict] = []
    for group in groups + [[i] for i in range(len(findings))]:
        members = [findings[i] for i in group if isinstance(i, int) and 0 <= i < len(findings) and i not in seen]
        seen.update(i for i in group if isinstance(i, int))
        if not members:
            continue
        lead = sorted(members, key=lambda f: (SEVERITY_ORDER.get(f.get("severity"), 3),
                                              f.get("source") != "rules", not f.get("quote_verified")))[0]
        combined = dict(lead)
        basis, ids = [], set()
        for member in [lead] + [m for m in members if m is not lead]:
            for item in member.get("legal_basis", []):
                if item["chunk_id"] not in ids and len(basis) < 3:
                    basis.append(item)
                    ids.add(item["chunk_id"])
        combined["legal_basis"] = basis
        combined["sources"] = sorted({m.get("source") or "?" for m in members})
        combined["merged"] = [m["title"] + " — " + normalize_space(m["problem"])[:200] for m in members if m is not lead]
        merged.append(combined)
    log(f"consolidation: {len(findings)} -> {len(merged)} findings")
    return merged


# --------------------------------------------------------------------------- report

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def render_markdown(report: dict) -> str:
    findings = sorted(report["findings"], key=lambda f: SEVERITY_ORDER.get(f.get("severity"), 3))
    legal = [f for f in findings if f.get("category") == "legal_conflict"]
    other = [f for f in findings if f.get("category") != "legal_conflict"]
    lines = [f"# Audit du contrat — {Path(report['contract']).name}", "",
             f"Modèle : `{report['model']}` · durée : {report['seconds']} s · "
             f"{len(legal)} irrégularités juridiques, {len(other)} défauts de rédaction/cohérence.", ""]
    if legal:
        lines += ["## Irrégularités au regard de la loi", ""]
        for number, f in enumerate(legal, 1):
            lines += [f"### {number}. {f['title']} ({f.get('severity', '?')})",
                      f"- **Clause** : {f.get('contract_reference') or '—'} — « {f.get('contract_quote', '')} »"
                      + ("" if f.get("quote_verified") else " *(citation non retrouvée mot pour mot)*"),
                      f"- **Problème** : {f['problem']}"]
            for related in f.get("merged", []):
                lines.append(f"  - *Aussi signalé* : {related}")
            for basis in f.get("legal_basis", []):
                lines.append(f"- **Base légale** : {basis['article']} — {basis['source']}, p. {basis['page']} : "
                             f"« {normalize_space(basis['quote'])[:300]} »")
            lines.append("")
    if other:
        lines += ["## Défauts de rédaction et de cohérence interne", ""]
        lines += [f"- **{f.get('contract_reference') or '—'}** — {f['title']} : {f['problem']}" for f in other]
        lines.append("")
    if report.get("to_review"):
        lines += ["## Points à faire vérifier par un juriste", ""]
        lines += [f"- **{r.get('contract_reference') or '—'}** — {r['title']} ({r.get('votes')} votes)" for r in report["to_review"]]
        lines.append("")
    if report.get("not_assessed"):
        lines += ["## Non vérifiable avec les textes fournis", ""]
        lines += [f"- **{r.get('contract_reference') or '—'}** — {r['title']}" for r in report["not_assessed"]]
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main

def served_model(client: LocalModelClient) -> str:
    """Ask the server what it actually serves (llama.cpp ignores the requested model name)."""
    for path, key in (("/props", "model_path"), ("/v1/models", None)):
        try:
            response = client._request(client.chat_url, path, method="GET", timeout=10)
        except Exception:
            continue
        if key and response.get(key):
            return str(response[key])
        if not key and response.get("data"):
            return ", ".join(str(m.get("root") or m.get("id")) for m in response["data"])
    return "unknown"


def hunt(args: argparse.Namespace) -> None:
    client = LocalModelClient(chat_url=args.chat_url, embedding_url=args.embedding_url,
                              chat_model=args.chat_model, timeout_seconds=args.timeout)
    actual = served_model(client)
    log(f"server {args.chat_url} serves: {actual}")
    # Cross-examination: candidates from one model, verification by another.
    judge = client
    if args.verify_url:
        judge = LocalModelClient(chat_url=args.verify_url, embedding_url=args.embedding_url,
                                 chat_model=args.verify_model or args.chat_model, timeout_seconds=args.timeout)
        actual += f" | verifier: {served_model(judge)}"
        log(f"verifier {args.verify_url} serves: {served_model(judge)}")
    started = time.time()
    index = LawIndex(client, attach_cards(load_articles(Path(args.db))))
    log(f"law index: {len(index.articles)} applicable articles")
    clauses = split_contract_clauses(extract_text(args.contract))
    thinking = not args.no_thinking
    with ThreadPoolExecutor(max_workers=5) as pool:
        legal_future = pool.submit(clause_candidates, client, index, clauses, args.k, args.workers, thinking, args.samples)
        rules_future = pool.submit(rule_candidates, client, index, clauses)
        review_future = pool.submit(contract_candidates, client, clauses, thinking, args.samples)
        holistic_futures = [pool.submit(holistic_candidates, client, index, clauses, thinking) for _ in range(args.holistic)]
        sweep_future = pool.submit(sweep_candidates, client, index, clauses, args.workers, thinking) if args.sweep else None
        legal = legal_future.result() + rules_future.result() + [f for fut in holistic_futures for f in fut.result()]
        legal += sweep_future.result() if sweep_future else []
        review = review_future.result()
    # Rules-layer findings are computed by code from extracted figures; only model claims are re-judged.
    model_claims = [f for f in legal if f.get("source") != "rules"]
    rules = [f for f in legal if f.get("source") == "rules"]
    verified = rules + (model_claims if args.no_verify else verify(judge, index, clauses, model_claims, args.workers, thinking, args.votes))
    findings = finalize(verified + review, index, clauses)
    kept: list[dict] = []
    for item in NOT_ASSESSED:
        if not any(similar(item["title"], f["title"]) for f in findings + kept):
            kept.append(item)
    NOT_ASSESSED[:] = kept
    legal_findings = consolidate(judge, [f for f in findings if f.get("category") == "legal_conflict"])
    drafting_findings = consolidate(judge, [f for f in findings if f.get("category") != "legal_conflict"])
    findings = legal_findings + drafting_findings
    report = {"contract": str(args.contract), "model": args.chat_model, "served_model": actual, "thinking": thinking,
              "seconds": round(time.time() - started), "candidates": len(legal) + len(review),
              "findings": findings, "to_review": TO_REVIEW, "not_assessed": NOT_ASSESSED, "rejected": REJECTED}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output).with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    log(f"done in {report['seconds']}s: {len(findings)} findings -> {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal_rag.hunter")
    parser.add_argument("command", choices=["build-cards", "hunt"])
    parser.add_argument("contract", nargs="?")
    parser.add_argument("--db", default=".legal-rag/legal.db")
    parser.add_argument("--chat-url", default="http://127.0.0.1:8080")
    parser.add_argument("--chat-model", default="local")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8081")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--k", type=int, default=8, help="articles retrieved per clause")
    parser.add_argument("--samples", type=int, default=1, help="independent checks per clause")
    parser.add_argument("--votes", type=int, default=1, help="verifier votes per candidate (majority wins)")
    parser.add_argument("--unanimous", action="store_true",
                        help="findings need every vote; majority-only candidates go to the review list")
    parser.add_argument("--holistic", type=int, default=0, help="whole-contract passes against the law digest")
    parser.add_argument("--sweep", action="store_true", help="check every applicable article against the contract")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="output/hunt.json")
    parser.add_argument("--cards", help="law-card file (default .legal-rag/cards.json)")
    parser.add_argument("--verify-url", help="separate server for verification/consolidation (cross-examination)")
    parser.add_argument("--verify-model", help="model name on --verify-url")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per model request (queue time included)")
    args = parser.parse_args()
    global CARDS_PATH, CARD_VECTORS_PATH, UNANIMOUS
    UNANIMOUS = args.unanimous
    if args.cards:
        CARDS_PATH = Path(args.cards)
        CARD_VECTORS_PATH = CARDS_PATH.with_name(CARDS_PATH.stem + "_vectors.json")
    if args.command == "build-cards":
        client = LocalModelClient(chat_url=args.chat_url, embedding_url=args.embedding_url,
                                  chat_model=args.chat_model, timeout_seconds=1800)
        build_cards(client, load_articles(Path(args.db)), args.workers)
    else:
        if not args.contract:
            parser.error("hunt needs a contract path")
        hunt(args)


if __name__ == "__main__":
    main()
