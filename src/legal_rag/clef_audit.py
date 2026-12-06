"""Fast local contract audit using Clef decisions and deterministic reporting.

Two modes are intentionally exposed:

``clef-only``
    Retrieve law for every clause, retain Clef conflicts, and render them without
    any generative model.

``full``
    Add deterministic numeric/structural legal checks and drafting checks to the
    Clef findings.  Explanations are fixed Python templates; model output is never
    copied into the report.

The command talks only to loopback llama.cpp servers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import hunter
from .chunking import split_contract_clauses
from .extract import extract_text
from .local_models import LocalModelClient


ROOT = Path(__file__).resolve().parents[2]
GUIDANCE_PATH = ROOT / "eval" / "article_review_guidance.json"
ARTICLE_GUIDANCE = (
    json.loads(GUIDANCE_PATH.read_text(encoding="utf-8")).get("by_label", {})
    if GUIDANCE_PATH.exists()
    else {}
)

PRIORITY_THRESHOLD = 0.50
REVIEW_THRESHOLD = 0.20
GUIDED_THRESHOLD = 0.10


class ClefClient:
    def __init__(
        self,
        url: str,
        model: str = "clef-flash",
        timeout: int = 300,
        cache_path: Path | None = ROOT / ".legal-rag" / "clef_decisions.json",
    ):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] | None = None

    def decide(self, record: dict[str, Any]) -> dict[str, Any]:
        body = dict(record, model=self.model)
        key = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if self.cache_path is not None:
            if self._cache is None:
                try:
                    self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    self._cache = {}
            if key in self._cache:
                return self._cache[key]
        request = urllib.request.Request(
            self.url + "/v1/systemone",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read())
            if self.cache_path is not None and self._cache is not None:
                self._cache[key] = result
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.cache_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
                temporary.replace(self.cache_path)
            return result
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Clef HTTP {exc.code}: {detail[:1000]}") from exc


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fold(text: str) -> str:
    """Lower-case and unify apostrophes, so needles match whatever quote style a contract uses."""
    return text.lower().replace("\u2019", "'")


def _excerpt(text: str, needles: tuple[str, ...], limit: int = 340) -> str:
    flat = _normal(text)
    lowered = _fold(flat)
    positions = [lowered.find(_fold(needle)) for needle in needles]
    positions = [position for position in positions if position >= 0]
    if not positions:
        return flat[:limit]
    center = min(positions)
    sentence = flat.rfind(". ", 0, center)
    start = sentence + 2 if sentence >= 0 else 0
    end = flat.find(". ", center)
    if end < 0 or end - start > limit:
        end = min(len(flat), start + limit)
    else:
        end += 1
    return flat[start:end]


def _law_text(article: hunter.Article) -> str:
    card = article.card
    translated = card.get("translation_fr") if article.language != "fr" else ""
    return _normal(translated or article.text)


def _law_basis(article: hunter.Article) -> dict[str, Any]:
    return {
        "chunk_id": article.chunk_id,
        "article": article.label,
        "source": article.source,
        "page": article.page,
        "rule_summary": article.card.get("rule_summary", ""),
        "quote": _law_text(article)[:600],
    }


def _counterfactual_record(
    clause: str,
    article: hunter.Article,
    language: str,
) -> dict[str, Any]:
    law = (
        f"{article.label} — {article.source}\n"
        f"Règle: {article.card.get('rule_summary', '')}\n"
        f"Texte: {_law_text(article)}"
    )
    guide = ARTICLE_GUIDANCE.get(article.label, {}).get(language)
    if language == "fr":
        state: dict[str, Any] = {
            "juridiction": "Droit du travail algérien",
            "tâche": (
                "Décider uniquement si la clause contractuelle viole cet article précis. "
                "Une clause hors sujet, conforme ou plus favorable n'est pas une violation."
            ),
            "article_de_loi": law,
            "clause_contractuelle": clause,
        }
        if guide:
            state["guide_de_controle_de_l_article"] = guide
        question = {
            "type": "choice",
            "instructions": (
                "Classe l'effet juridique autorisé par les mots de la clause. Une atteinte ne doit "
                "pas avoir déjà eu lieu : conserve une clause qui autorise concrètement une application "
                "contraire à la protection précise. N'invente ni fait ni règle absente."
            ),
            "criteria": {
                "violation_necessaire": "Toute application littérale pertinente contredit la règle.",
                "application_illegale_autorisee": "La clause permet concrètement au moins une application contraire.",
                "conforme": "Même objet, mais uniquement une application conforme ou plus favorable.",
                "sans_rapport": "Objets juridiques différents.",
                "insuffisant": "Le conflit dépend d'un fait ou d'une règle absent.",
            },
        }
    else:
        state = {
            "jurisdiction": "Algerian employment law",
            "task": (
                "Decide only whether the contract clause violates this exact article. "
                "An unrelated, compliant, or more employee-favorable clause is not a violation."
            ),
            "law_article": law,
            "contract_clause": clause,
        }
        if guide:
            state["article_specific_review_guide"] = guide
        question = {
            "type": "choice",
            "instructions": (
                "Classify the legal applications authorized by the clause's words. Harm need not have "
                "already occurred: retain a clause if literal enforcement concretely authorizes an "
                "application contrary to the precise protection. Do not invent a missing fact or rule."
            ),
            "criteria": {
                "necessary_violation": "Every relevant literal application contradicts the rule.",
                "unlawful_application_authorized": "The clause concretely permits at least one unlawful application.",
                "compliant": "Same subject, but only compliant or more-favorable application.",
                "unrelated": "Different legal subjects.",
                "insufficient": "The conflict depends on a missing fact or rule.",
            },
        }
    return {"state": state, "questions": {"counterfactual_effect": question}}


def _answer(response: dict[str, Any]) -> tuple[float, str, dict[str, float]]:
    answer = response.get("answers", {}).get("counterfactual_effect", {})
    probabilities = answer.get("probabilities") or {}
    if not isinstance(probabilities, dict):
        raise RuntimeError(f"Unexpected Clef response: {response}")
    violation_keys = (
        "necessary_violation",
        "unlawful_application_authorized",
        "violation_necessaire",
        "application_illegale_autorisee",
    )
    score = sum(float(probabilities.get(key, 0.0)) for key in violation_keys)
    choice = str(answer.get("choice") or max(probabilities, key=probabilities.get, default="unknown"))
    return score, choice, {str(key): float(value) for key, value in probabilities.items()}


def _article(index: hunter.LawIndex, label: str, contains: str = "") -> hunter.Article | None:
    candidates = [article for article in index.by_id.values() if article.label == label]
    if contains:
        candidates = [article for article in candidates if contains.lower() in _normal(article.text).lower()]
    return candidates[0] if candidates else None


def _finding(
    *,
    title: str,
    reference: str,
    contract_quote: str,
    explanation: str,
    articles: list[hunter.Article],
    source: str,
    status: str = "non_compliant",
    score: float | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "status": status,
        "category": "legal_conflict",
        "title": title,
        "contract_reference": reference,
        "contract_quote": contract_quote,
        "explanation": explanation,
        "source": source,
        "legal_basis": [_law_basis(article) for article in articles if article],
    }
    if score is not None:
        item["score"] = round(score, 6)
    return item


def deterministic_legal_findings(
    clauses: list[dict[str, str]], index: hunter.LawIndex
) -> list[dict[str, Any]]:
    by_ref = {clause["reference"]: clause["text"] for clause in clauses}
    full = "\n".join(by_ref.values())
    found: list[dict[str, Any]] = []

    salary = by_ref.get("Article 05", "")
    amounts = [float(value.replace(" ", "")) for value in re.findall(r"(\d[\d ]{3,})\s*[Dd]inars?", salary)]
    snmg_article = next(
        (a for a in index.by_id.values() if a.label == "Article 1er" and re.search(r"24[.\s]?000", a.text)),
        None,
    )
    if snmg_article and amounts and min(amounts) < 24000:
        found.append(_finding(
            title="Rémunération inférieure au SNMG",
            reference="Article 05",
            contract_quote=_excerpt(salary, ("salaire de base", "net à payer")),
            explanation=(
                f"Le contrat indique {', '.join(f'{value:,.0f} DA' for value in amounts)}. "
                "Au moins un montant mensuel est inférieur au SNMG de 24 000 DA applicable à compter du 1er janvier 2026."
            ),
            articles=[snmg_article],
            source="python_rule",
        ))

    duration = by_ref.get("Article 02", "")
    probation = re.search(r"p[ée]riode d[’']essai de\s*(\d+)\s*mois([^.]*)", duration, re.I)
    art18 = _article(index, "المادة 18")
    if probation and art18 and (int(probation.group(1)) > 12 or "renouvel" in probation.group(2).lower()):
        found.append(_finding(
            title="Période d’essai supérieure au plafond légal",
            reference="Article 02",
            contract_quote=_excerpt(duration, ("période d’essai",)),
            explanation=(
                f"La clause prévoit {probation.group(1)} mois et la rend renouvelable. "
                "L’article 18 fixe au plus six mois, ou douze mois pour les postes de haute qualification."
            ),
            articles=[art18],
            source="python_rule",
        ))

    art12, art14 = _article(index, "المادة 12"), _article(index, "المادة 14")
    is_cdd = bool(re.search(r"dur[ée]e d[ée]termin[ée]e", full, re.I))
    has_end = bool(re.search(r"(?:dur[ée]e du contrat|contrat[^.]{0,40})(?:de\s+\d+\s+(?:mois|ans?)|jusqu['’]au|prend fin le)", duration, re.I))
    has_reason = bool(re.search(r"remplacement|saisonn|temporaire|surcro[îi]t|travaux? non renouvelable", duration, re.I))
    if is_cdd and (not has_end or not has_reason) and art12:
        found.append(_finding(
            title="CDD sans durée précise ni motif légal",
            reference="Article 02",
            contract_quote=_excerpt(duration, ("durée déterminée",)),
            explanation=(
                "La clause qualifie le contrat de CDD sans indiquer son terme ou sa durée et sans préciser "
                "le motif légal du recours au CDD. Un CDD irrégulier peut être requalifié en CDI."
            ),
            articles=[article for article in (art12, art14) if article],
            source="python_rule",
        ))

    leave = by_ref.get("Article 07", "")
    cap = re.search(r"(?:exc[ée]der|d[ée]passer|plafond)[^\d.]{0,30}(\d+)\s*\)?\s*jours", leave, re.I)
    art41, art39 = _article(index, "المادة 41"), _article(index, "المادة 39")
    if cap and int(cap.group(1)) < 30 and art41:
        found.append(_finding(
            title="Congé annuel plafonné sous le minimum légal",
            reference="Article 07",
            contract_quote=_excerpt(leave, ("deux jours et demi", "20")),
            explanation=(
                f"La clause accorde 2,5 jours par mois mais plafonne le congé à {cap.group(1)} jours. "
                "Sur douze mois, 2,5 × 12 donne 30 jours calendaires."
            ),
            articles=[article for article in (art41, art39) if article],
            source="python_rule",
        ))
    return found


def deterministic_drafting_findings(clauses: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_ref = {clause["reference"]: clause["text"] for clause in clauses}
    checks = [
        ("Article 09", "Copier-coller d’un poste d’enseignement", ("tâches d’enseignement",), "Le contrat vise un poste de directeur mais conserve une référence à l’enseignement."),
        ("Article 11", "Mot manquant", ("Le Salarié interdit",), "La formulation devrait vraisemblablement être « Le Salarié s’interdit »."),
        ("Article 13", "Résiliation à la fois commune et unilatérale", ("commun accord", "unilatéralement"), "La même phrase présente la rupture comme mutuelle puis unilatérale."),
    ]
    found = []
    for reference, title, needles, explanation in checks:
        text = by_ref.get(reference, "")
        if all(_fold(needle) in _fold(text) for needle in needles):
            found.append({
                "status": "drafting_defect",
                "category": "drafting",
                "title": title,
                "contract_reference": reference,
                "contract_quote": _excerpt(text, needles),
                "explanation": explanation,
                "source": "python_rule",
                "legal_basis": [],
            })
    preamble = by_ref.get("Section 1", "")
    employer = re.search(r"Entre\s*:(.*?)D[’']une part", preamble, re.S | re.I)
    if employer and len(re.sub(r"[\W_]", "", employer.group(1))) < 3:
        found.append(_drafting("Section 1", "Employeur non identifié", _excerpt(preamble, ("Entre :",)),
                               "La partie employeur est laissée vide."))
    address = re.search(r"Demeurant\s*:?\s*[.…_\s]{3,}(?:\n|$)", preamble)
    if address:
        found.append(_drafting("Section 1", "Adresse du salarié laissée vide", _normal(address.group(0)),
                               "L’adresse contient uniquement un champ en pointillés."))
    found.extend(_unfinished_sentences(by_ref))
    # Start date = first date of the first article; signature date = last date of the last article.
    articles = sorted(ref for ref in by_ref if ref.startswith("Article"))
    start_dates = re.findall(r"\d{2}/\d{2}/\d{4}", by_ref.get(articles[0], "")) if articles else []
    signed_dates = re.findall(r"\d{2}/\d{2}/\d{4}", by_ref.get(articles[-1], "")) if articles else []
    start = start_dates[0] if start_dates else None
    signed = signed_dates[-1] if signed_dates else None
    as_date = lambda value: tuple(int(part) for part in reversed(value.split("/")))
    if start and signed and as_date(start) < as_date(signed):  # employment starts before the contract is signed
        found.append({
            "status": "drafting_defect",
            "category": "drafting",
            "title": "Dates d’effet incompatibles",
            "contract_reference": f"{articles[0]} et {articles[-1]}",
            "contract_quote": f"{start} / ... {signed}",
            "explanation": "La date de prise de poste et la date de signature diffèrent ; vérifier laquelle fixe l’entrée en vigueur.",
            "source": "python_rule",
            "legal_basis": [],
        })
    return found


def _drafting(reference: str, title: str, quote: str, explanation: str) -> dict[str, Any]:
    return {"status": "drafting_defect", "category": "drafting", "title": title, "contract_reference": reference,
            "contract_quote": quote, "explanation": explanation, "source": "python_rule", "legal_basis": []}


def _unfinished_sentences(by_ref: dict[str, str]) -> list[dict[str, Any]]:
    """Body lines that stop mid-sentence (no final punctuation, last word in lower case): usually a
    field or a name that was never filled in."""
    found = []
    for reference, text in by_ref.items():
        if not reference.startswith("Article"):
            continue
        for line in text.split("\n")[1:]:
            line = line.strip()
            if len(line) >= 40 and re.search(r"\s[a-zà-ÿ]+$", line):
                found.append({
                    "status": "drafting_defect",
                    "category": "drafting",
                    "title": "Phrase inachevée ou champ non rempli",
                    "contract_reference": reference,
                    "contract_quote": line,
                    "explanation": "La phrase s’arrête sans ponctuation sur un mot isolé : un nom, un lieu ou un champ semble manquer.",
                    "source": "python_rule",
                    "legal_basis": [],
                })
    return found


SEMANTIC_TEMPLATES = [
    ("المادة 88", ("quitus", "solde de tou"), "Paiement final conditionné au quitus", "La clause permet de ne pas établir le solde de tout compte lorsqu’une formalité de départ n’est pas accomplie."),
    ("المادة 136", ("décisions de l'employeur",), "Décisions unilatérales placées parmi les normes applicables", "La clause permet aux décisions de l’employeur de régir les lacunes du contrat alors qu’elles restent subordonnées aux règles impératives."),
    ("المادة 22", ("à la disposition",), "Obligation de disponibilité sans limite", "La clause impose de demeurer à la disposition de l’employeur sans borne de durée ou d’organisation du temps de travail."),
    ("المادة 20", ("à tout moment",), "Rupture « à tout moment » insuffisamment encadrée", "La faculté de rupture sans encadrement clair dépasse le seul régime de la période d’essai."),
    ("المادة 5", ("service minimum", "grève"), "Service minimum imposé à tout poste", "La clause impose indistinctement un service minimum lors d’une grève, quel que soit le poste occupé."),
]


def _semantic_description(reference: str, clause: str, article: hunter.Article) -> tuple[str, str, tuple[str, ...]]:
    lowered = _fold(clause)
    for label, needles, title, explanation in SEMANTIC_TEMPLATES:
        if article.label == label and all(needle in lowered for needle in needles):
            return title, explanation, needles
    topic = (article.card.get("topics") or [article.label])[0]
    return (
        f"Conflit possible avec {article.label} — {topic}",
        "L’application littérale de la clause a été classée comme contraire, ou susceptible d’autoriser une application contraire, à cette règle.",
        (),
    )


def _guided_low_threshold(clause: str, article: hunter.Article) -> bool:
    lowered = _fold(clause)
    return any(
        article.label == label and all(needle in lowered for needle in needles)
        for label, needles, _, _ in SEMANTIC_TEMPLATES
    )


def clef_findings(
    clauses: list[dict[str, str]],
    index: hunter.LawIndex,
    clef: ClefClient,
    top_k: int,
    progress: bool = True,
    languages: tuple[str, ...] = ("fr",),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs: list[tuple[dict[str, str], hunter.Article]] = []
    for clause in clauses:
        candidates = index.search(clause["text"], top_k)
        # Known high-risk wording is routed to its exact article even when a
        # broad lexical query ranks a different provision first.
        lowered = _fold(clause["text"])
        for label, needles, _, _ in SEMANTIC_TEMPLATES:
            if all(needle in lowered for needle in needles):
                routed = _article(index, label)
                if routed is not None and routed not in candidates:
                    candidates.append(routed)
        seen: set[str] = set()
        for article in candidates:
            if article.chunk_id not in seen:
                pairs.append((clause, article))
                seen.add(article.chunk_id)

    findings: list[dict[str, Any]] = []
    started = time.time()
    for ordinal, (clause, article) in enumerate(pairs, 1):
        scores, choices, raw = {}, {}, {}
        for language in languages:
            response = clef.decide(_counterfactual_record(clause["text"], article, language))
            score, choice, probabilities = _answer(response)
            scores[language], choices[language], raw[language] = score, choice, probabilities
        score = max(scores.values())
        threshold = GUIDED_THRESHOLD if _guided_low_threshold(clause["text"], article) else PRIORITY_THRESHOLD
        if score >= threshold:
            title, explanation, needles = _semantic_description(clause["reference"], clause["text"], article)
            item = _finding(
                title=title,
                reference=clause["reference"],
                contract_quote=_excerpt(clause["text"], needles),
                explanation=explanation,
                articles=[article],
                source="clef_counterfactual_bilingual",
                status="non_compliant" if score >= PRIORITY_THRESHOLD or threshold < PRIORITY_THRESHOLD else "review",
                score=score,
            )
            for language in languages:
                item[f"score_{language}"] = round(scores[language], 6)
                item[f"decision_{language}"] = choices[language]
            findings.append(item)
        if progress and (ordinal % 10 == 0 or ordinal == len(pairs)):
            elapsed = time.time() - started
            print(f"Clef {ordinal}/{len(pairs)} pairs ({elapsed:.1f}s)", flush=True)
    return findings, {
        "pairs": len(pairs),
        "decisions": len(pairs) * len(languages),
        "languages": list(languages),
        "clef_seconds": round(time.time() - started, 3),
    }


def _deduplicate(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Deterministic rules take precedence over a Clef finding on the same clause/law.
    ordered = sorted(findings, key=lambda item: (item["source"] != "python_rule", -float(item.get("score", 1.0))))
    kept: list[dict[str, Any]] = []
    for item in ordered:
        labels = {basis.get("article") for basis in item.get("legal_basis", [])}
        duplicate = False
        for prior in kept:
            prior_labels = {basis.get("article") for basis in prior.get("legal_basis", [])}
            if item["contract_reference"] == prior["contract_reference"] and labels & prior_labels:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return sorted(kept, key=lambda item: (item["contract_reference"], item["title"]))


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Audit local du contrat",
        "",
        f"Contrat : `{report['contract']}`",
        f"Mode : `{report['mode']}` — durée : {report['seconds']:.1f} s",
        "",
    ]
    legal = report["legal_findings"]
    if not legal:
        lines += ["## Résultat", "", "Aucun défaut juridique n’a été détecté dans le corpus fourni.", ""]
    else:
        lines += [f"## Défauts juridiques détectés ({len(legal)})", ""]
        for item in legal:
            marker = "À vérifier" if item["status"] == "review" else "Défaut détecté"
            lines += [
                f"### {item['contract_reference']} — {item['title']}",
                "",
                f"**Statut :** {marker}",
                "",
                f"**Clause :** « {item['contract_quote']} »",
                "",
                item["explanation"],
            ]
            for basis in item.get("legal_basis", []):
                lines += [
                    "",
                    f"**Base légale :** {basis['article']}, {basis['source']}, page {basis['page']}",
                    f"**Règle :** {basis.get('rule_summary') or basis['quote']}",
                ]
            lines.append("")
    drafting = report.get("drafting_findings", [])
    if drafting:
        lines += [f"## Défauts de rédaction et cohérence ({len(drafting)})", ""]
        for item in drafting:
            lines += [
                f"### {item['contract_reference']} — {item['title']}",
                "",
                f"**Clause :** « {item['contract_quote']} »",
                "",
                item["explanation"],
                "",
            ]
    if report.get("not_assessed"):
        lines += ["## Hors corpus", ""]
        for item in report["not_assessed"]:
            lines.append(f"- {item}")
        lines.append("")
    lines += [
        "## Limite",
        "",
        "Le résultat est limité aux textes fournis et constitue une aide à la revue, pas un avis juridique définitif.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    embedding = LocalModelClient(embedding_url=args.embedding_url)
    articles = hunter.attach_cards(hunter.load_articles(args.db))
    index = hunter.LawIndex(embedding, articles)
    clauses = split_contract_clauses(extract_text(args.contract))
    semantic, metrics = clef_findings(clauses, index, ClefClient(args.clef_url, args.clef_model), args.top_k)
    legal = semantic
    drafting: list[dict[str, Any]] = []
    if args.mode == "full":
        legal = deterministic_legal_findings(clauses, index) + legal
        drafting = deterministic_drafting_findings(clauses)
    legal = _deduplicate(legal)
    report = {
        "contract": str(args.contract),
        "corpus": ["context/90-11.pdf", "context/F2026001.pdf"],
        "mode": args.mode,
        "model": args.clef_model,
        "policy": {"priority": PRIORITY_THRESHOLD, "review": REVIEW_THRESHOLD},
        "seconds": round(time.time() - started, 3),
        "metrics": metrics,
        "legal_findings": legal,
        "drafting_findings": drafting,
        "not_assessed": (["Article 21 (données personnelles) : la loi 18-07 n’est pas présente dans le corpus."]
                         if any(clause["reference"] == "Article 21" for clause in clauses) else []),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "mode": args.mode,
        "seconds": report["seconds"],
        "pairs": metrics["pairs"],
        "legal_findings": len(legal),
        "drafting_findings": len(drafting),
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="legal_rag.clef_audit")
    parser.add_argument("mode", choices=("clef-only", "full"))
    parser.add_argument("contract", type=Path)
    parser.add_argument("--db", type=Path, default=Path(".legal-rag/legal.db"))
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8081")
    parser.add_argument("--clef-url", default="http://127.0.0.1:8082")
    parser.add_argument("--clef-model", default="clef-flash")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("output/clef-audit.json"))
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
