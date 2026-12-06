#!/usr/bin/env python3
"""Pair exam: can a model judge ONE contract clause against ONE law article?

Items come from both answer keys:
- violation: each reference defect's clause + its main article (answer: yes);
- hard negative: a clause known to be compliant + the articles retrieval would pair it with
  (answer: no) — what a sweep over many articles feeds a model all day;
- easy negative: a defective clause + an unrelated article (answer: no).

Usage: pair_exam.py build                      -> eval/pair_exam.json (needs embedding server :8081)
       pair_exam.py run --chat-url URL --name N [--no-thinking]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from legal_rag import hunter  # noqa: E402
from legal_rag.chunking import split_contract_clauses  # noqa: E402
from legal_rag.extract import extract_text  # noqa: E402
from legal_rag.local_models import LocalModelClient  # noqa: E402
from retrieval_bench import CLAUSE_OF, META  # noqa: E402

EXAM = Path("eval/pair_exam.json")

SYSTEM = """Tu es juriste en droit du travail algérien. On te donne UNE clause d'un contrat de
travail et UN article de loi. La clause viole-t-elle cet article (elle le contredit, dépasse sa
limite, réduit le droit qu'il accorde, ou donne à l'employeur ce que l'article interdit) ?
Si l'article ne concerne pas la clause, ou si la clause le respecte, la réponse est non.
Réponds en JSON : {"explanation": "...", "violation": true|false}"""

SCHEMA = {"type": "object",
          "properties": {"explanation": {"type": "string", "maxLength": 600}, "violation": {"type": "boolean"}},
          "required": ["explanation", "violation"], "additionalProperties": False}


STEPS_SYSTEM = """Tu es juriste en droit du travail algérien. On te donne UNE clause d'un contrat de
travail et UN article de loi. Procède dans cet ordre :
1. article_rule : ce que l'article impose, interdit ou limite (avec ses chiffres).
2. same_subject : la clause traite-t-elle du même sujet que l'article ? (ex. un article sur le
   repos hebdomadaire ne concerne pas une clause de confidentialité).
3. clause_says : ce que la clause prévoit sur ce sujet (avec ses chiffres).
4. conflict : la contradiction précise entre 1 et 3, ou "aucune".
5. violation : true SEULEMENT si same_subject est vrai ET qu'il existe une contradiction précise
   (limite dépassée, droit réduit, interdiction contournée). Une clause plus favorable au salarié,
   muette, ou sur un autre sujet n'est PAS une violation.
Réponds en JSON : {"article_rule","same_subject","clause_says","conflict","violation"}"""

STEPS_SCHEMA = {"type": "object",
                "properties": {"article_rule": {"type": "string", "maxLength": 400},
                               "same_subject": {"type": "boolean"},
                               "clause_says": {"type": "string", "maxLength": 400},
                               "conflict": {"type": "string", "maxLength": 400},
                               "violation": {"type": "boolean"}},
                "required": ["article_rule", "same_subject", "clause_says", "conflict", "violation"],
                "additionalProperties": False}

# Worked examples on an article that is not in the exam (Law 90-11 Art. 28, night work under 19).
EXAMPLES = """
EXEMPLES (article 28 de la loi 90-11 : « Il n'est pas permis d'employer les travailleurs des deux
sexes dont l'âge est inférieur à dix-neuf (19) ans complets dans tout travail nocturne. »)
- Clause : « Le salarié, âgé de 17 ans, pourra être affecté aux équipes de nuit selon les
  besoins du service. » -> violation = true (mineur de 19 ans affecté au travail de nuit).
- Clause : « La salariée, âgée de 27 ans, travaille en équipe de nuit de 22 h à 5 h. »
  -> violation = false (même sujet, mais la salariée a plus de 19 ans).
- Clause : « Le salarié s'engage à garder le secret sur les informations de l'entreprise. »
  -> violation = false (autre sujet : la confidentialité n'a rien à voir avec le travail de nuit).
"""

GATE_SYSTEM = """On te donne UNE clause d'un contrat de travail et UN article de loi. Question unique :
la clause porte-t-elle sur la matière que règle cet article (même objet : salaire, durée du
travail, congés, essai, rupture, grève...) ? Ne juge pas la conformité.
Réponds en JSON : {"explanation": "...", "same_subject": true|false}"""

GATE_SCHEMA = {"type": "object",
               "properties": {"explanation": {"type": "string", "maxLength": 300}, "same_subject": {"type": "boolean"}},
               "required": ["explanation", "same_subject"], "additionalProperties": False}

FREE_SYSTEM = """Tu es juriste en droit du travail algérien. On te donne UNE clause d'un contrat de
travail et UN article de loi. La clause viole-t-elle cet article (elle le contredit, dépasse sa
limite, réduit le droit qu'il accorde, ou donne à l'employeur ce que l'article interdit) ?
Si l'article ne concerne pas la clause, ou si la clause le respecte, la réponse est non.
Analyse librement, avec tes propres mots. Termine par une dernière ligne, exactement :
CONCLUSION : OUI   (la clause viole l'article)
ou
CONCLUSION : NON   (elle ne le viole pas, ou l'article ne la concerne pas)"""

FREE_EXAMPLES = EXAMPLES.replace("violation = true", "CONCLUSION : OUI").replace("violation = false", "CONCLUSION : NON")

FREE_PROMPTS = {"base": FREE_SYSTEM, "fewshot": FREE_SYSTEM.replace("Analyse librement", FREE_EXAMPLES + "\nAnalyse librement")}

PROMPTS = {
    "base": (SYSTEM, SCHEMA),
    "steps": (STEPS_SYSTEM, STEPS_SCHEMA),
    "fewshot": (SYSTEM.replace("Réponds en JSON", EXAMPLES + "Réponds en JSON"), SCHEMA),
    "steps_fewshot": (STEPS_SYSTEM.replace("Réponds en JSON", EXAMPLES + "Réponds en JSON"), STEPS_SCHEMA),
}


def law_block(article: hunter.Article) -> str:
    card = article.card
    return (f"{article.label} ({'Loi 90-11' if article.language == 'ar' else 'Décret 26-01'})\n"
            f"{card.get('translation_fr') or article.text}\nRègle : {card.get('rule_summary', '')}")


def build() -> None:
    articles = hunter.attach_cards(hunter.load_articles(Path(".legal-rag/legal.db")))
    applicable = [a for a in articles if a.card.get("applies_to_employment_contracts")]
    by_label = {a.label: a for a in applicable if a.language == "ar"}
    snmg = next(a for a in applicable if a.label == "Article 1er" and "24" in a.text and "000" in a.text)
    by_label["Article 1er"] = snmg
    index = hunter.LawIndex(LocalModelClient(), articles)
    index.general = []
    random.seed(7)
    items = []
    for gold_path, mapping in CLAUSE_OF.items():
        gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
        clauses = {c["reference"]: c["text"] for c in split_contract_clauses(extract_text(gold["contract"]))}
        for item in gold["legal"]:
            clause = clauses[mapping[item["id"]]]
            main = by_label[item["articles"][0]]
            items.append({"kind": "violation", "id": item["id"], "clause": clause, "article": law_block(main),
                          "article_id": main.chunk_id, "article_label": main.label, "expected": True})
            unrelated = random.choice([a for a in applicable if a.label not in item["articles"] and a.label not in META
                                       and a not in index.search(clause, 16)])
            items.append({"kind": "easy_negative", "id": item["id"], "clause": clause, "article": law_block(unrelated),
                          "article_id": unrelated.chunk_id, "article_label": unrelated.label, "expected": False})
        for trap in gold["known_false_positives"]:
            if trap["match"] != ["."]:
                continue  # only whole clauses that are compliant
            clause = clauses[trap["clause"]]
            for article in [a for a in index.search(clause, 8) if a.label not in META][:3]:
                items.append({"kind": "hard_negative", "id": trap["id"], "clause": clause, "article": law_block(article),
                              "article_id": article.chunk_id, "article_label": article.label, "expected": False})
    EXAM.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: sum(i["kind"] == k for i in items) for k in ("violation", "hard_negative", "easy_negative")})


def run(args: argparse.Namespace) -> None:
    items = json.loads(EXAM.read_text(encoding="utf-8"))
    client = LocalModelClient(chat_url=args.chat_url, chat_model=args.model, timeout_seconds=1800)
    served = hunter.served_model(client)
    thinking = not args.no_thinking
    started = time.time()

    base_prompt = "base" if args.prompt == "gate" else args.prompt
    system, schema = PROMPTS.get(base_prompt, PROMPTS["base"])

    def ask_free(item: dict) -> tuple[bool | None, str]:
        user = f"ARTICLE DE LOI :\n{item['article']}\n\nCLAUSE DU CONTRAT :\n{item['clause']}"
        try:
            content, reasoning = client.chat(system=FREE_PROMPTS[args.prompt], user=user, thinking=thinking,
                                             temperature=0.6 if thinking else 0.2, max_tokens=args.max_tokens)
        except Exception as exc:
            return None, f"error: {str(exc)[:200]}"
        found = re.findall(r"CONCLUSION\s*:?\s*\**\s*(OUI|NON)\b", content + "\n" + reasoning[-600:], re.I)
        return (found[-1].upper() == "OUI" if found else None), content[-400:]

    def ask(item: dict) -> tuple[bool | None, str]:
        if args.format == "free":
            return ask_free(item)
        user = f"ARTICLE DE LOI :\n{item['article']}\n\nCLAUSE DU CONTRAT :\n{item['clause']}"
        try:
            if args.prompt == "gate":
                gate = hunter.ask_json(client, GATE_SYSTEM, user, GATE_SCHEMA, thinking=thinking, max_tokens=args.max_tokens)
                if gate.get("same_subject") is False:
                    return False, "gate: " + str(gate.get("explanation", ""))
            answer = hunter.ask_json(client, system, user, schema, thinking=thinking, max_tokens=args.max_tokens)
            verdict = answer.get("violation")
            if args.prompt.startswith("steps") and answer.get("same_subject") is False:
                verdict = False  # the prompt's own rule, enforced in code
            return (verdict if isinstance(verdict, bool) else None), json.dumps(answer, ensure_ascii=False)[:400]
        except Exception as exc:  # unparseable answer counts as wrong
            return None, f"error: {str(exc)[:200]}"

    def judge(item: dict) -> dict:
        votes = [ask(item) for _ in range(args.votes)]
        yes = sum(v is True for v, _ in votes)
        no = sum(v is False for v, _ in votes)
        verdict = None if yes == no == 0 else yes > no
        return dict(item, verdict=verdict, votes=[v for v, _ in votes], explanation=votes[0][1])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(judge, items))
    seconds = time.time() - started
    stats = {}
    for kind in ("violation", "hard_negative", "easy_negative"):
        rows = [r for r in results if r["kind"] == kind]
        correct = sum(r["verdict"] is r["expected"] for r in rows)
        stats[kind] = f"{correct}/{len(rows)}"
    invalid = sum(r["verdict"] is None for r in results)
    out = Path(f"output/pair_exam/{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"served": served, "thinking": thinking, "prompt": args.prompt, "format": args.format, "votes": args.votes, "seconds": round(seconds), "stats": stats,
                               "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.name:<34} violations caught {stats['violation']:>6}  hard negatives correct {stats['hard_negative']:>6}  "
          f"easy negatives correct {stats['easy_negative']:>6}  invalid {invalid}  {seconds / len(items):.1f}s/pair  [{served}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "run"])
    parser.add_argument("--chat-url", default="http://127.0.0.1:8083")
    parser.add_argument("--name", default="model")
    parser.add_argument("--model", default="local", help="model name the server expects")
    parser.add_argument("--prompt", choices=["base", "steps", "fewshot", "steps_fewshot", "gate"], default="base")
    parser.add_argument("--format", choices=["json", "free"], default="json",
                        help="free: no JSON anywhere; the model ends with 'CONCLUSION : OUI/NON'")
    parser.add_argument("--votes", type=int, default=1, help="answers per pair, majority wins")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4000)
    args = parser.parse_args()
    build() if args.command == "build" else run(args)


if __name__ == "__main__":
    main()
