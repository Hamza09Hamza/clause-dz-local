#!/usr/bin/env python3
"""Evaluate a SystemOne-style decision model on the legal clause/article exam.

This is deliberately separate from ``pair_exam.py``. Generative chat models emit a
verdict; decision models emit probabilities, so the useful questions are also how
well calibrated those probabilities are and which threshold meets a false-positive
budget.

The runner is intended for a CUDA host (currently Colab):

    python eval/decision_exam.py run \
      --model Cloudflare/clef-flash --variants direct_en,joint_en
    python eval/decision_exam.py score output/decision_exam/clef-flash.json

No document is uploaded by this program. It reads the already-derived pair exam.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAM = ROOT / "eval" / "pair_exam.json"
DEFAULT_OUTPUT = ROOT / "output" / "decision_exam" / "clef-flash.json"
GUIDANCE_PATH = ROOT / "eval" / "article_review_guidance.json"
ARTICLE_GUIDANCE = json.loads(GUIDANCE_PATH.read_text(encoding="utf-8"))["by_label"] if GUIDANCE_PATH.exists() else {}


def _state(item: dict[str, Any], language: str = "en", reverse: bool = False) -> dict[str, Any]:
    if language == "fr":
        task = (
            "Déterminer uniquement si la clause contractuelle viole cet article précis. "
            "Une clause hors sujet, silencieuse, conforme ou plus favorable n'est pas une violation."
        )
        state = {
            "juridiction": "Droit du travail algérien",
            "tâche": task,
            "article_de_loi": item["article"],
            "clause_contractuelle": item["clause"],
        }
    else:
        task = (
            "Decide only whether the contract clause violates this exact law article. "
            "An unrelated, silent, compliant, or more employee-favorable clause is not a violation."
        )
        state = {
            "jurisdiction": "Algerian employment law",
            "task": task,
            "law_article": item["article"],
            "contract_clause": item["clause"],
        }
    if reverse:
        keys = list(state)
        state = {key: state[key] for key in reversed(keys)}
    return state


def make_record(item: dict[str, Any], variant: str) -> tuple[dict[str, Any], str]:
    """Return a Clef record and the probability expression used as the verdict."""
    language = "fr" if variant.endswith("_fr") else "en"
    reverse = "reverse" in variant
    state = _state(item, language=language, reverse=reverse)

    if variant.startswith("doctrine"):
        if language == "fr":
            state["principes_d_interpretation"] = [
                "Une rémunération exigible ne peut pas être retardée ou rendue conditionnelle par une formalité administrative sans rapport avec son exigibilité.",
                "Le règlement intérieur et les décisions unilatérales de l'employeur restent subordonnés aux règles légales impératives et ne peuvent régir un cas d'une façon moins favorable.",
                "L'obligation de rester à la disposition de l'employeur peut relever du temps de travail ou d'astreinte et doit donc rester bornée par les limites légales ; une simple obligation de loyauté ou de confidentialité ne suffit pas.",
                "Il faut distinguer un effet juridique opératoire d'un simple risque hypothétique sans appui dans les mots de la clause.",
            ]
        else:
            state["interpretive_principles"] = [
                "Pay that is legally due cannot be delayed or made conditional on an administrative formality unrelated to when that pay is due.",
                "Internal rules and unilateral employer decisions remain subordinate to mandatory law and cannot govern a case on less-favorable terms.",
                "A duty to remain at the employer's disposal can constitute work or on-call time and must therefore remain bounded by statutory working-time limits; ordinary loyalty or confidentiality alone is not enough.",
                "Distinguish an operative legal effect from a merely hypothetical risk unsupported by the clause's words.",
            ]
    elif variant.startswith("routed"):
        label = item.get("article_label", "")
        guidance = ARTICLE_GUIDANCE.get(label, {}).get(language)
        if guidance:
            state["guide_de_controle_de_l_article" if language == "fr" else "article_specific_review_guide"] = guidance

    if "contrast" in variant and item.get("article_contrasts"):
        contrast = item["article_contrasts"]
        state["law_only_contrast_examples"] = {
            "rule": contrast.get("rule", ""),
            "violating_clause_example": contrast.get("violating", ""),
            "compliant_clause_example": contrast.get("compliant", ""),
            "unrelated_clause_example": contrast.get("unrelated", ""),
            "instruction": "Use these as structural examples only; decide the supplied clause from its own words.",
        }

    if variant.startswith("direct"):
        if language == "fr":
            instruction = (
                "La clause contredit-elle cet article, dépasse-t-elle une limite qu'il fixe, "
                "réduit-elle un droit qu'il garantit, ou omet-elle une exigence que cet article "
                "rend obligatoire dans cette clause ?"
            )
            criteria = {
                "true": "Même objet et contradiction juridique précise démontrable dans les deux textes.",
                "false": "Objets différents, conformité, silence non interdit, ambiguïté, ou clause plus favorable.",
            }
        else:
            instruction = (
                "Does the clause contradict this article, exceed a limit it sets, reduce a right "
                "it guarantees, or omit a detail that this article requires this clause to state?"
            )
            criteria = {
                "true": "Same subject and a precise legal conflict is demonstrable from both texts.",
                "false": "Different subject, compliance, non-prohibited silence, ambiguity, or a more favorable term.",
            }
        questions = {"violation": {"type": "noul", "instructions": instruction, "criteria": criteria}}
        expression = "violation"

    elif variant.startswith("choice"):
        instruction = (
            "Qualifie exactement la relation entre la clause et l'article."
            if language == "fr"
            else "Classify the exact relationship between the clause and the article."
        )
        criteria = {
            "violation": (
                "Même objet et conflit juridique précis : limite dépassée, droit réduit, interdiction "
                "contournée ou mention obligatoire absente."
                if language == "fr"
                else "Same subject with a precise legal conflict: exceeded limit, reduced right, evaded prohibition, or required term missing."
            ),
            "compliant": (
                "Même objet, mais la clause respecte l'article ou est plus favorable au salarié."
                if language == "fr"
                else "Same subject, but the clause obeys the article or is more favorable to the employee."
            ),
            "unrelated": (
                "La clause et l'article règlent des objets différents."
                if language == "fr"
                else "The clause and article regulate different subjects."
            ),
            "insufficient": (
                "Les seuls textes fournis ne permettent pas de prouver un conflit précis."
                if language == "fr"
                else "The supplied texts alone do not prove a precise conflict."
            ),
        }
        questions = {"relationship": {"type": "choice", "instructions": instruction, "criteria": criteria}}
        expression = "relationship.violation"

    elif variant.startswith("joint"):
        if language == "fr":
            questions = {
                "same_subject": {
                    "type": "noul",
                    "instructions": "La clause et l'article règlent-ils le même objet juridique précis ?",
                    "criteria": {
                        "true": "Même objet juridique précis.",
                        "false": "Simple vocabulaire commun ou objets juridiques différents.",
                    },
                },
                "explicit_conflict": {
                    "type": "noul",
                    "instructions": "Peut-on citer dans les deux textes une contradiction juridique précise ?",
                    "criteria": {
                        "true": "Une obligation, interdiction, limite ou condition de l'article est contrariée par la clause.",
                        "false": "Aucune contradiction précise démontrable dans les seuls textes fournis.",
                    },
                },
                "relationship": {
                    "type": "choice",
                    "instructions": "Décision juridique finale sur cette paire seulement.",
                    "criteria": {
                        "violation": "Même objet et conflit précis démontré.",
                        "not_violation": "Conforme, hors sujet, silencieux sans interdiction, plus favorable ou preuve insuffisante.",
                    },
                },
            }
        else:
            questions = {
                "same_subject": {
                    "type": "noul",
                    "instructions": "Do the clause and article regulate the same precise legal subject?",
                    "criteria": {
                        "true": "They regulate the same precise legal subject.",
                        "false": "They merely share words or regulate different legal subjects.",
                    },
                },
                "explicit_conflict": {
                    "type": "noul",
                    "instructions": "Can a precise legal contradiction be quoted from the two supplied texts?",
                    "criteria": {
                        "true": "The clause conflicts with an obligation, prohibition, limit, condition, or mandatory contract detail in the article.",
                        "false": "No precise contradiction is demonstrable from only these texts.",
                    },
                },
                "relationship": {
                    "type": "choice",
                    "instructions": "Make the final legal decision for only this pair.",
                    "criteria": {
                        "violation": "Same subject and a precise conflict is demonstrated.",
                        "not_violation": "Compliant, unrelated, permissibly silent, more favorable, or insufficient evidence.",
                    },
                },
            }
        # A conservative conjunction. Raw component scores are retained so other
        # combinations can be calibrated later without rerunning the model.
        expression = "geomean(same_subject,explicit_conflict,relationship.violation)"
    elif "counterfactual" in variant:
        if language == "fr":
            instruction = (
                "Classe l'effet juridique autorisé par les mots de la clause. Il n'est pas nécessaire que "
                "l'atteinte se soit déjà produite : conserve une clause qui, appliquée littéralement, autorise "
                "une application contraire à la protection précise de l'article. N'invente toutefois ni fait "
                "ni règle absente."
            )
            criteria = {
                "violation_necessaire": "Toute application littérale pertinente contredit la règle.",
                "application_illegale_autorisee": "Les mots de la clause permettent concrètement au moins une application contraire à la règle.",
                "conforme": "La clause traite le même objet mais ne permet qu'une application conforme ou plus favorable.",
                "sans_rapport": "Les textes règlent des objets juridiques différents.",
                "insuffisant": "Le conflit dépend d'un fait ou d'une règle absent des textes fournis.",
            }
        else:
            instruction = (
                "Classify the legal applications authorized by the clause's words. Harm need not have already "
                "occurred: retain a clause if literal enforcement concretely authorizes an application contrary "
                "to the article's precise protection. Do not invent a missing fact or rule."
            )
            criteria = {
                "necessary_violation": "Every relevant literal application contradicts the rule.",
                "unlawful_application_authorized": "The clause's words concretely permit at least one application contrary to the rule.",
                "compliant": "The clause concerns the same subject but permits only compliant or more-favorable application.",
                "unrelated": "The texts regulate different legal subjects.",
                "insufficient": "The conflict depends on a fact or rule absent from the supplied texts.",
            }
        questions = {"counterfactual_effect": {"type": "choice", "instructions": instruction, "criteria": criteria}}
        expression = (
            "sum(counterfactual_effect.violation_necessaire,counterfactual_effect.application_illegale_autorisee)"
            if language == "fr"
            else "sum(counterfactual_effect.necessary_violation,counterfactual_effect.unlawful_application_authorized)"
        )
    elif "appeal" in variant:
        if language == "fr":
            questions = {
                "contestation_salarie": {
                    "type": "choice",
                    "instructions": "Quelle est la meilleure contestation fondée uniquement sur les mots de la clause et cet article ?",
                    "criteria": {
                        "forte": "La clause contredit ou permet concrètement de contourner la protection précise.",
                        "defendable": "Un effet indirect contraire est textuellement défendable mais non certain.",
                        "aucune": "Aucun lien juridique précis ne soutient une contestation.",
                    },
                },
                "defense_employeur": {
                    "type": "choice",
                    "instructions": "Quelle est la meilleure défense de conformité fondée uniquement sur les deux textes ?",
                    "criteria": {
                        "conformite_claire": "La clause respecte clairement la règle ou est plus favorable.",
                        "objet_different": "Les textes règlent des objets juridiques différents.",
                        "preuve_insuffisante": "La contestation exige un fait ou une règle absent.",
                        "aucune_defense": "Les mots fournis établissent un conflit direct ou indirect sans défense textuelle valable.",
                    },
                },
                "decision_apres_contradictoire": {
                    "type": "choice",
                    "instructions": "Décision après avoir comparé la meilleure contestation et la meilleure défense.",
                    "criteria": {
                        "violation": "La contestation précise l'emporte sur la défense.",
                        "revision_juridique": "La contestation indirecte reste raisonnablement défendable et mérite une seconde revue.",
                        "non_violation": "La défense de conformité, d'absence de rapport ou d'insuffisance l'emporte.",
                    },
                },
            }
            expression = "sum(decision_apres_contradictoire.violation,decision_apres_contradictoire.revision_juridique)"
        else:
            questions = {
                "employee_challenge": {
                    "type": "choice",
                    "instructions": "What is the strongest challenge grounded only in the clause's words and this article?",
                    "criteria": {
                        "strong": "The clause contradicts or concretely permits evasion of the precise protection.",
                        "arguable": "A contrary indirect effect is textually defensible but not certain.",
                        "none": "No precise legal link supports a challenge.",
                    },
                },
                "employer_defense": {
                    "type": "choice",
                    "instructions": "What is the strongest compliance defense grounded only in the two texts?",
                    "criteria": {
                        "clear_compliance": "The clause clearly obeys the rule or is more favorable.",
                        "different_subject": "The texts regulate different legal subjects.",
                        "insufficient_evidence": "The challenge requires a missing fact or rule.",
                        "no_valid_defense": "The supplied words establish a direct or indirect conflict with no valid textual defense.",
                    },
                },
                "adversarial_decision": {
                    "type": "choice",
                    "instructions": "Decide after comparing the strongest challenge with the strongest defense.",
                    "criteria": {
                        "violation": "The precise challenge outweighs the defense.",
                        "legal_review": "The indirect challenge remains reasonably defensible and warrants second review.",
                        "not_violation": "Compliance, different subject, or insufficient-evidence defense prevails.",
                    },
                },
            }
            expression = "sum(adversarial_decision.violation,adversarial_decision.legal_review)"
    elif "mechanism" in variant:
        if language == "fr":
            questions = {
                "same_subject": {
                    "type": "noul",
                    "instructions": "La clause et l'article ont-ils le même objet juridique précis, directement ou par l'effet opératoire de la clause ?",
                },
                "textual_mechanism": {
                    "type": "noul",
                    "instructions": "Les mots de la clause créent-ils un mécanisme concret qui impose, autorise, conditionne, retarde ou supprime quelque chose ?",
                },
                "adverse_effect": {
                    "type": "noul",
                    "instructions": "Ce mécanisme peut-il concrètement dépasser une limite ou réduire, retarder ou contourner la protection précise de l'article ?",
                },
                "relationship": {
                    "type": "choice",
                    "instructions": "Décision finale fondée uniquement sur les deux textes et le guide de l'article.",
                    "criteria": {
                        "direct_violation": "Contradiction explicite avec la règle.",
                        "indirect_violation": "Mécanisme textuel concret produisant un effet contraire à la protection.",
                        "compliant": "Même sujet, sans effet moins favorable.",
                        "unrelated": "Objets juridiques différents.",
                        "insufficient": "Le conflit exigerait un fait ou une règle absent.",
                    },
                },
            }
        else:
            questions = {
                "same_subject": {
                    "type": "noul",
                    "instructions": "Do the clause and article concern the same precise legal subject, directly or through the clause's operative effect?",
                },
                "textual_mechanism": {
                    "type": "noul",
                    "instructions": "Do the clause's words create a concrete mechanism that requires, authorizes, conditions, delays, or removes something?",
                },
                "adverse_effect": {
                    "type": "noul",
                    "instructions": "Can that mechanism concretely exceed a limit or reduce, delay, or evade the article's precise protection?",
                },
                "relationship": {
                    "type": "choice",
                    "instructions": "Make the final decision using only the two texts and the article guide.",
                    "criteria": {
                        "direct_violation": "Explicit contradiction of the rule.",
                        "indirect_violation": "Concrete textual mechanism with an effect contrary to the protection.",
                        "compliant": "Same subject without a less-favorable effect.",
                        "unrelated": "Different legal subjects.",
                        "insufficient": "Conflict requires an absent fact or rule.",
                    },
                },
            }
        expression = "sum(relationship.direct_violation,relationship.indirect_violation)"
    elif variant.startswith("effect") or variant.startswith("doctrine") or variant.startswith("routed"):
        instruction = (
            "Qualifie l'effet juridique concret de l'application littérale de la clause au regard de cet article. "
            "Un conflit peut être indirect : conditionner ou retarder un droit, étendre une obligation au-delà "
            "d'une limite, ou permettre à une règle unilatérale moins favorable de produire effet."
            if language == "fr"
            else "Classify the concrete legal effect of literally enforcing the clause under this article. "
            "A conflict may be indirect: conditioning or delaying a right, extending an obligation beyond a "
            "limit, or allowing a less-favorable unilateral rule to take effect."
        )
        criteria = {
            "direct_violation": (
                "La clause contredit expressément une obligation, interdiction, limite ou mention obligatoire."
                if language == "fr"
                else "The clause expressly contradicts an obligation, prohibition, limit, or mandatory term."
            ),
            "indirect_violation": (
                "Sans reprendre les mêmes mots, l'effet opératoire de la clause peut priver, retarder, réduire "
                "ou contourner la protection précise de l'article."
                if language == "fr"
                else "Without using the same words, the clause's operative effect can deny, delay, reduce, or evade the article's precise protection."
            ),
            "compliant": (
                "La clause traite le même objet mais respecte l'article ou est plus favorable."
                if language == "fr"
                else "The clause concerns the same subject and complies with the article or is more favorable."
            ),
            "unrelated": (
                "Les deux textes règlent des objets juridiques différents."
                if language == "fr"
                else "The texts regulate different legal subjects."
            ),
            "insufficient": (
                "Un conflit nécessiterait une règle ou un fait absent des textes fournis."
                if language == "fr"
                else "A conflict would require a rule or fact absent from the supplied texts."
            ),
        }
        questions = {"relationship": {"type": "choice", "instructions": instruction, "criteria": criteria}}
        expression = "sum(relationship.direct_violation,relationship.indirect_violation)"
    elif variant.startswith("protective"):
        instruction = (
            "L'application littérale de la clause peut-elle conduire le salarié à recevoir moins ou plus tard, "
            "travailler davantage, perdre un choix protégé, ou subir une règle unilatérale moins favorable que "
            "ce que cet article permet ? Compte les effets conditionnels ou indirects, mais pas une possibilité "
            "purement spéculative sans lien textuel précis."
            if language == "fr"
            else "Could literal enforcement of the clause make the worker receive less or later, work more, "
            "lose a protected choice, or be governed by a less-favorable unilateral rule than this article "
            "permits? Count conditional or indirect effects, but not purely speculative possibilities without "
            "a precise textual link."
        )
        questions = {
            "adverse_effect": {
                "type": "noul",
                "instructions": instruction,
                "criteria": {
                    "true": (
                        "Un effet concret de la clause réduit ou contourne la protection précise de l'article."
                        if language == "fr"
                        else "A concrete effect of the clause reduces or evades the article's precise protection."
                    ),
                    "false": (
                        "Aucun effet défavorable précis n'est démontré par les deux textes."
                        if language == "fr"
                        else "The two texts demonstrate no precise adverse effect."
                    ),
                },
            }
        }
        expression = "adverse_effect"
    elif variant.startswith("risk"):
        instruction = (
            "Décide si cette paire doit être transmise à un second juriste. Privilégie le rappel : conserve aussi "
            "un conflit indirect plausible s'il repose sur les mots de la clause et la protection de l'article."
            if language == "fr"
            else "Decide whether this pair should be escalated to a second legal reviewer. Favor recall: retain "
            "a plausible indirect conflict when grounded in the clause's words and the article's protection."
        )
        criteria = {
            "clear_conflict": (
                "Contradiction directe ou effet défavorable certain."
                if language == "fr"
                else "Direct contradiction or certain adverse legal effect."
            ),
            "plausible_conflict": (
                "Conflit indirect défendable qui mérite vérification juridique."
                if language == "fr"
                else "Defensible indirect conflict that warrants legal verification."
            ),
            "no_conflict": (
                "Même objet mais conforme, plus favorable, ou aucun conflit textuel défendable."
                if language == "fr"
                else "Same subject but compliant, more favorable, or no defensible textual conflict."
            ),
            "unrelated": (
                "Objets juridiques différents."
                if language == "fr"
                else "Different legal subjects."
            ),
        }
        questions = {"risk": {"type": "choice", "instructions": instruction, "criteria": criteria}}
        expression = "sum(risk.clear_conflict,risk.plausible_conflict)"
    else:
        raise ValueError(f"unknown variant: {variant}")

    return {"id": item["id"], "state": state, "questions": questions}, expression


def _load_release_module(model_dir: Path):
    source = model_dir / "joint_schema_model.py"
    spec = importlib.util.spec_from_file_location("clef_joint_schema_model", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _probability_map(encoded: Any, logits: list[Any]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for question, question_logits in zip(encoded.questions, logits):
        values = question_logits.float().softmax(-1).detach().cpu().tolist()
        result[question.question_id] = dict(zip(question.option_ids, values))
    return result


def _primary_probability(probabilities: dict[str, dict[str, float]], expression: str) -> float:
    if expression == "violation":
        return probabilities["violation"]["true"]
    if expression == "relationship.violation":
        return probabilities["relationship"]["violation"]
    if expression == "adverse_effect":
        return probabilities["adverse_effect"]["true"]
    if expression.startswith("sum(") and expression.endswith(")"):
        terms = [term.strip() for term in expression[4:-1].split(",")]
        values = []
        for term in terms:
            question, option = term.split(".", maxsplit=1)
            values.append(probabilities[question][option])
        return sum(values)
    if expression.startswith("geomean"):
        values = [
            probabilities["same_subject"]["true"],
            probabilities["explicit_conflict"]["true"],
            probabilities["relationship"]["violation"],
        ]
        return math.prod(max(value, 1e-12) for value in values) ** (1 / len(values))
    raise ValueError(expression)


def run(args: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(args.model))
    release = _load_release_module(model_dir)
    model, processor = release.load_release_model(model_dir, device=args.device)
    device = torch.device(args.device)
    items = json.loads(Path(args.exam).read_text(encoding="utf-8"))
    variants = [variant.strip() for variant in args.variants.split(",") if variant.strip()]
    rows: list[dict[str, Any]] = []
    started = time.time()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint() -> None:
        payload = {
            "model": args.model,
            "model_revision": model_dir.name,
            "exam": str(args.exam),
            "variants": sorted({row["variant"] for row in rows}, key=variants.index),
            "requested_variants": variants,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "seconds": round(time.time() - started, 3),
            "rows": rows,
        }
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for variant in variants:
        variant_started = time.time()
        encoded_rows = []
        expressions = []
        for item in items:
            record, expression = make_record(item, variant)
            encoded_rows.append(
                release.encode_record(
                    processor.tokenizer,
                    record,
                    processor=processor,
                    max_length=args.max_length,
                    max_state_tokens=args.max_state_tokens,
                )
            )
            expressions.append(expression)

        for offset in range(0, len(items), args.batch_size):
            encoded_batch = encoded_rows[offset : offset + args.batch_size]
            batch = release.collate_records(encoded_batch, processor.tokenizer.pad_token_id, device)
            with torch.inference_mode():
                batch_logits = model(batch)
            for local_index, (encoded, logits) in enumerate(zip(encoded_batch, batch_logits)):
                index = offset + local_index
                item = items[index]
                probability_map = _probability_map(encoded, logits)
                rows.append(
                    {
                        "case_index": index,
                        "variant": variant,
                        "kind": item["kind"],
                        "id": item["id"],
                        "article_label": item.get("article_label"),
                        "expected": bool(item["expected"]),
                        "p_violation": _primary_probability(probability_map, expressions[index]),
                        "probabilities": probability_map,
                    }
                )
            completed = min(offset + args.batch_size, len(items))
            print(f"{variant}: {completed}/{len(items)}", flush=True)

        elapsed = time.time() - variant_started
        print(f"{variant}: {elapsed:.1f}s ({elapsed / len(items):.3f}s/pair)", flush=True)

        # Each schema is independently useful. Preserve it immediately in case a
        # transient Colab session ends during a later experimental variant.
        checkpoint()

    checkpoint()
    payload = json.loads(output.read_text(encoding="utf-8"))
    print(json.dumps(score_payload(payload), ensure_ascii=False, indent=2), flush=True)


def _confusion(rows: list[dict[str, Any]], threshold: float) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for row in rows:
        predicted = row["p_violation"] >= threshold
        expected = row["expected"]
        if predicted and expected:
            tp += 1
        elif predicted:
            fp += 1
        elif expected:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _thresholds(rows: list[dict[str, Any]]) -> list[float]:
    values = sorted({float(row["p_violation"]) for row in rows})
    return [0.0] + values + [min(1.0, (values[-1] if values else 0.0) + 1e-9), 1.000000001]


def _best_at_fp(rows: list[dict[str, Any]], fp_budget: int) -> dict[str, Any]:
    candidates = []
    for threshold in _thresholds(rows):
        counts = _confusion(rows, threshold)
        if counts["fp"] <= fp_budget:
            candidates.append((counts["tp"], -counts["fp"], -threshold, threshold, counts))
    _, _, _, threshold, counts = max(candidates)
    return {"threshold": round(threshold, 6), **counts}


def _average_precision(rows: list[dict[str, Any]]) -> float:
    ranked = sorted(rows, key=lambda row: row["p_violation"], reverse=True)
    positives = sum(row["expected"] for row in ranked)
    if not positives:
        return 0.0
    seen = hit = total = 0.0
    for row in ranked:
        seen += 1
        if row["expected"]:
            hit += 1
            total += hit / seen
    return total / positives


def _auroc(rows: list[dict[str, Any]]) -> float:
    positive = [row["p_violation"] for row in rows if row["expected"]]
    negative = [row["p_violation"] for row in rows if not row["expected"]]
    if not positive or not negative:
        return 0.0
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def _ece(rows: list[dict[str, Any]], bins: int = 10) -> float:
    total = len(rows)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        bucket = [row for row in rows if low <= row["p_violation"] < high or (index == bins - 1 and row["p_violation"] == 1)]
        if bucket:
            confidence = statistics.mean(row["p_violation"] for row in bucket)
            frequency = statistics.mean(float(row["expected"]) for row in bucket)
            error += len(bucket) / total * abs(confidence - frequency)
    return error


def _cross_validated(rows: list[dict[str, Any]], fp_rate: float = 0.05) -> dict[str, Any]:
    # Keep every row sharing a finding id in the same fold (a true pair and its
    # easy-negative counterpart must never leak across calibration/test). Assign
    # sorted hashes round-robin so a small benchmark cannot accidentally produce
    # an empty fold.
    identifiers = sorted(
        {row["id"] for row in rows},
        key=lambda value: hashlib.sha256(value.encode("utf-8")).digest(),
    )
    fold_of = {identifier: index % 5 for index, identifier in enumerate(identifiers)}
    predictions = []
    thresholds = []
    for fold in range(5):
        train = [row for row in rows if fold_of[row["id"]] != fold]
        test = [row for row in rows if fold_of[row["id"]] == fold]
        negatives = sum(not row["expected"] for row in train)
        budget = math.floor(negatives * fp_rate)
        calibrated = _best_at_fp(train, budget)
        threshold = calibrated["threshold"]
        thresholds.append(threshold)
        predictions.extend({**row, "predicted": row["p_violation"] >= threshold} for row in test)
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for row in predictions:
        key = "tp" if row["predicted"] and row["expected"] else "fp" if row["predicted"] else "fn" if row["expected"] else "tn"
        counts[key] += 1
    return {"target_fp_rate": fp_rate, "fold_thresholds": thresholds, **counts}


def score_payload(payload: dict[str, Any]) -> dict[str, Any]:
    summaries = {}
    for variant in payload["variants"]:
        rows = [row for row in payload["rows"] if row["variant"] == variant]
        brier = statistics.mean((row["p_violation"] - float(row["expected"])) ** 2 for row in rows)
        by_kind = {}
        for kind in sorted({row["kind"] for row in rows}):
            kind_rows = [row for row in rows if row["kind"] == kind]
            counts = _confusion(kind_rows, 0.5)
            by_kind[kind] = {"correct": counts["tp"] + counts["tn"], "total": len(kind_rows)}
        summaries[variant] = {
            "at_0.5": _confusion(rows, 0.5),
            "by_kind_at_0.5": by_kind,
            "auroc": round(_auroc(rows), 6),
            "average_precision": round(_average_precision(rows), 6),
            "brier": round(brier, 6),
            "ece_10": round(_ece(rows), 6),
            "best_zero_fp": _best_at_fp(rows, 0),
            "best_one_fp": _best_at_fp(rows, 1),
            "best_three_fp": _best_at_fp(rows, 3),
            "cross_validated_5pct_fp": _cross_validated(rows, 0.05),
        }
    return {"model": payload.get("model"), "seconds": payload.get("seconds"), "variants": summaries}


def score(path: str) -> None:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    print(json.dumps(score_payload(payload), ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--model", default="Cloudflare/clef-flash")
    run_parser.add_argument("--exam", type=Path, default=DEFAULT_EXAM)
    run_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run_parser.add_argument(
        "--variants",
        default="direct_en,direct_fr,choice_en,choice_fr,joint_en,joint_fr,effect_en,effect_fr,protective_en,protective_fr,risk_en,risk_fr",
    )
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--batch-size", type=int, default=1)
    run_parser.add_argument("--max-length", type=int, default=4096)
    run_parser.add_argument("--max-state-tokens", type=int, default=3000)

    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("path")
    args = parser.parse_args()
    run(args) if args.command == "run" else score(args.path)


if __name__ == "__main__":
    main()
