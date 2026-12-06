#!/usr/bin/env python3
"""Prompt lab: search prompt designs for a tiny model on the one-clause / one-article question.

Every variant is scored by token probability: the model answers with one label token and we read
P(violation) from the first-token logprobs, so the "says yes to everything" bias becomes a threshold
instead of a failure. Prompts are *selected on the dev items only* (derived from the CDD); the
held-out items (derived from the CDI) are used to check the winners.

Commands
  prompt_lab.py sweep   --servers 8101,8102,8103 [--random N]    run OFAT + random variants (resumable)
  prompt_lab.py report  [--top 15]                               leaderboard (dev-selected, test-checked)
  prompt_lab.py ensemble [--k 5]                                 average the top-k diverse variants
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import cycle
from pathlib import Path

EXAM = Path("eval/pair_exam.json")
RESULTS = Path("output/prompt_lab/results.jsonl")
CARDS2 = Path(".legal-rag/cards_v2.json")
_CARDS2: dict = {}


def cards2() -> dict:
    global _CARDS2
    if not _CARDS2 and CARDS2.exists():
        _CARDS2 = json.loads(CARDS2.read_text(encoding="utf-8"))
    return _CARDS2


def use_exam(path: str) -> None:
    """Switch the exam file; results are kept per exam so numbers never mix."""
    global EXAM, RESULTS
    EXAM = Path(path)
    RESULTS = Path(f"output/prompt_lab/results_{EXAM.stem}.jsonl") if EXAM.stem != "pair_exam" else RESULTS

# --------------------------------------------------------------------------- text parts

PERSONAS = {
    "none": {"fr": "", "en": ""},
    "juriste": {"fr": "Tu es juriste en droit du travail algérien.", "en": "You are an Algerian labour-law lawyer."},
    "inspecteur": {"fr": "Tu es inspecteur du travail algérien et tu contrôles la conformité des contrats de travail.",
                   "en": "You are an Algerian labour inspector checking employment contracts for compliance."},
    "juge": {"fr": "Tu es juge au tribunal du travail algérien.", "en": "You are a judge at an Algerian labour court."},
    "correcteur": {"fr": "Tu es un système de vérification automatique : tu compares une clause à un article de loi avec rigueur.",
                   "en": "You are an automatic checker: you compare a clause with a law article rigorously."},
}

DEFN = {
    "fr": "Il y a violation quand la clause contredit l'article, dépasse sa limite, réduit le droit qu'il accorde, ou donne à l'employeur ce que l'article interdit.",
    "en": "A violation means the clause contradicts the article, exceeds its limit, reduces the right it grants, or gives the employer what the article forbids.",
}

EXTRAS = {
    "subject": {"fr": "Vérifie d'abord que la clause traite du même sujet que l'article ; sinon la réponse est NON (pas de violation).",
                "en": "First check that the clause is about the same subject as the article; if not, there is no violation."},
    "numeric": {"fr": "Compare les chiffres de la clause (durées, montants, pourcentages, nombre de jours) à ceux de l'article.",
                "en": "Compare the numbers in the clause (durations, amounts, percentages, days) with those of the article."},
    "direction": {"fr": "Une clause plus favorable au salarié que l'article n'est pas une violation.",
                  "en": "A clause that is more favourable to the employee than the article is not a violation."},
    "conservative": {"fr": "En cas de doute, considère qu'il n'y a pas de violation.",
                     "en": "When in doubt, assume there is no violation."},
    "sensitive": {"fr": "Signale toute violation possible, même partielle ou indirecte.",
                  "en": "Report any possible violation, even partial or indirect."},
}

# frame -> (question fr, question en, answering "yes" means violation?)
FRAMES = {
    "violation": ("Cette clause viole-t-elle cet article de loi ?", "Does this clause violate this law article?", True),
    "compliance": ("Cette clause respecte-t-elle cet article de loi ?", "Does this clause comply with this law article?", False),
    "conflict": ("Y a-t-il une contradiction entre la clause et la règle posée par l'article ?",
                 "Is there a contradiction between the clause and the rule set by the article?", True),
    "rights": ("La clause prive-t-elle le salarié d'un droit garanti par l'article, ou lui impose-t-elle ce que l'article interdit ou limite ?",
               "Does the clause deprive the employee of a right the article guarantees, or impose what the article forbids or limits?", True),
    "nli": ("Quelle est la relation entre la clause et l'article ?\nA) La clause contredit l'article.\nB) La clause est compatible avec l'article, ou ne le concerne pas.",
            "What is the relationship between the clause and the article?\nA) The clause contradicts the article.\nB) The clause is compatible with the article, or unrelated to it.", True),
}

# vocab -> (yes label, no label, answer instruction fr, en, positive token set, negative token set)
VOCABS = {
    "oui_non": ("OUI", "NON", "Réponds uniquement par OUI ou NON.", "Answer with OUI or NON only.", {"O", "OU", "OUI"}, {"N", "NO", "NON"}),
    "yn": ("YES", "NO", "Réponds uniquement par YES ou NO.", "Answer with YES or NO only.", {"Y", "YE", "YES"}, {"N", "NO"}),
    "ab": ("A", "B", "Réponds uniquement par la lettre A (oui) ou B (non).", "Answer with the letter A (yes) or B (no) only.", {"A"}, {"B"}),
    "digits": ("1", "0", "Réponds uniquement par 1 (oui) ou 0 (non).", "Answer with 1 (yes) or 0 (no) only.", {"1"}, {"0"}),
}

# few-shot pool on articles that are NOT part of the exam (Law 90-11 art. 15, 28, 32, 49); balanced yes/no
SHOTS = [
    ("Art. 28 : Les travailleurs de moins de 19 ans ne peuvent pas être employés dans un travail nocturne.",
     "Le salarié, âgé de 17 ans, pourra être affecté aux équipes de nuit de 22 h à 6 h selon les besoins du service.", True),
    ("Art. 32 : Les heures supplémentaires donnent droit à une majoration de salaire d'au moins 50 % du salaire horaire normal.",
     "Le salarié s'engage à respecter la confidentialité des informations de l'entreprise.", False),
    ("Art. 32 : Les heures supplémentaires donnent droit à une majoration de salaire d'au moins 50 % du salaire horaire normal.",
     "Les heures supplémentaires sont rémunérées au taux horaire normal, sans aucune majoration.", True),
    ("Art. 28 : Les travailleurs de moins de 19 ans ne peuvent pas être employés dans un travail nocturne.",
     "La salariée, âgée de 27 ans, est affectée à l'équipe de nuit de 22 h à 6 h.", False),
    ("Art. 15 : L'âge minimum d'embauche est fixé à 16 ans, sauf pour les contrats de formation.",
     "Le présent contrat engage M. X, âgé de 14 ans, en qualité de manœuvre.", True),
    ("Art. 32 : Les heures supplémentaires donnent droit à une majoration de salaire d'au moins 50 % du salaire horaire normal.",
     "Les heures supplémentaires sont majorées de 60 % du salaire horaire normal.", False),
    ("Art. 49 : L'employeur ne peut pas suspendre ou rompre le contrat de travail pendant le congé annuel du salarié.",
     "L'employeur pourra mettre fin au contrat, même pendant le congé annuel du salarié, s'il le juge nécessaire.", True),
    ("Art. 49 : L'employeur ne peut pas suspendre ou rompre le contrat de travail pendant le congé annuel du salarié.",
     "Le congé annuel sera pris en deux périodes, après accord entre le salarié et l'employeur.", False),
]

# --------------------------------------------------------------------------- variants

@dataclass(frozen=True)
class Variant:
    persona: str = "juriste"
    lang: str = "fr"
    frame: str = "violation"
    vocab: str = "oui_non"
    defn: bool = True
    order: str = "clause_first"      # clause_first | article_first
    form: str = "full"               # full | rule | both
    fmt: str = "plain"               # plain | xml | md
    fs_k: int = 0
    fs_mode: str = "block"           # block | turns
    extras: tuple = ()
    sandwich: bool = False

    @property
    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)

    @property
    def label(self) -> str:
        base = Variant()
        diff = [f"{k}={v}" for k, v in asdict(self).items() if v != asdict(base)[k]]
        return ", ".join(diff) or "baseline"


def parse_article(block: str) -> tuple[str, str, str]:
    header, rest = block.split("\n", 1)
    body, _, rule = rest.rpartition("\nRègle : ")
    return header, body.strip(), rule.strip()


def contrast(card: dict) -> str:
    lines = []
    if card.get("violating"):
        lines.append(f"Exemple de clause qui VIOLE cet article : « {card['violating']} »")
    if card.get("compliant"):
        lines.append(f"Exemple de clause CONFORME à cet article : « {card['compliant']} »")
    return "\n".join(lines)


def render(v: Variant, clause: str, article: str, rule: str, header: str, card: dict | None = None) -> str:
    card = card or {}
    forms = {"full": f"{header}\n{article}", "rule": f"{header}\n{rule}", "both": f"{header}\n{article}\nRègle : {rule}"}
    if card:
        forms["rule2"] = f"{header}\nRègle : {card.get('rule') or rule}"
        forms["rule2_ex"] = f"{header}\nRègle : {card.get('rule') or rule}\n{contrast(card)}"
        forms["full_ex"] = f"{header}\n{article}\n{contrast(card)}"
    art = forms.get(v.form, forms["both"])
    parts = [("clause", "CLAUSE DU CONTRAT" if v.lang == "fr" else "CONTRACT CLAUSE", clause),
             ("article", "ARTICLE DE LOI" if v.lang == "fr" else "LAW ARTICLE", art)]
    if v.order == "article_first":
        parts.reverse()
    if v.fmt == "xml":
        return "\n".join(f"<{tag}>\n{text}\n</{tag}>" for tag, _, text in parts)
    if v.fmt == "md":
        return "\n\n".join(f"## {title.capitalize()}\n{text}" for _, title, text in parts)
    return "\n\n".join(f"{title} :\n{text}" for _, title, text in parts)


def question(v: Variant) -> str:
    q_fr, q_en, _ = FRAMES[v.frame]
    vocab = VOCABS[v.vocab]
    q = q_fr if v.lang == "fr" else q_en
    # the nli frame and the letter vocab carry their own answer format
    answer = vocab[2] if v.lang == "fr" else vocab[3]
    if v.frame == "nli":
        answer = "Réponds uniquement par la lettre A ou B." if v.lang == "fr" else "Answer with the letter A or B only."
    return f"{q}\n{answer}"


def yes_means_violation(v: Variant) -> bool:
    return FRAMES[v.frame][2]


def answer_label(v: Variant, violation: bool) -> str:
    if v.frame == "nli":
        return "A" if violation else "B"
    yes = violation if yes_means_violation(v) else not violation
    vocab = VOCABS[v.vocab]
    return vocab[0] if yes else vocab[1]


def token_sets(v: Variant) -> tuple[set, set]:
    if v.frame == "nli":
        return {"A"}, {"B"}
    return VOCABS[v.vocab][4], VOCABS[v.vocab][5]


def build_messages(v: Variant, item: dict) -> list[dict]:
    system_parts = [PERSONAS[v.persona][v.lang]]
    if v.defn:
        system_parts.append(DEFN[v.lang])
    system_parts += [EXTRAS[e][v.lang] for e in v.extras]
    system = "\n".join(p for p in system_parts if p)
    header, body, rule = parse_article(item["article"])
    card = cards2().get(item.get("chunk_id", ""))
    final = render(v, item["clause"], body, rule, header, card) + "\n\n" + question(v)
    if v.sandwich:
        final += "\n\n" + (FRAMES[v.frame][0] if v.lang == "fr" else FRAMES[v.frame][1])
    messages = [{"role": "system", "content": system}] if system else []
    shots = SHOTS[: v.fs_k]
    if shots and v.fs_mode == "turns":
        for art_text, clause_text, violation in shots:
            h, b = art_text.split(" : ", 1)
            messages.append({"role": "user", "content": render(v, clause_text, b, b, h) + "\n\n" + question(v)})
            messages.append({"role": "assistant", "content": answer_label(v, violation)})
    elif shots:
        lines = []
        for art_text, clause_text, violation in shots:
            lines.append(f"- {art_text}\n  Clause : « {clause_text} »\n  Réponse : {answer_label(v, violation)}")
        final = ("EXEMPLES :\n" + "\n".join(lines) + "\n\nÀ TOI :\n" + final)
    messages.append({"role": "user", "content": final})
    return messages


# --------------------------------------------------------------------------- scoring

def query(url: str, messages: list[dict]) -> list[dict]:
    payload = {"model": "x", "messages": messages, "max_tokens": 3, "temperature": 0, "logprobs": True,
               "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(request, timeout=600).read())
    return reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]


def violation_score(v: Variant, top: list[dict]) -> float | None:
    pos_set, neg_set = token_sets(v)
    pos = neg = 0.0
    for entry in top:
        token = entry["token"].strip().upper()
        if token in pos_set:
            pos += math.exp(entry["logprob"])
        elif token in neg_set:
            neg += math.exp(entry["logprob"])
    if pos + neg < 0.2:
        return None
    p_yes = pos / (pos + neg)
    return p_yes if yes_means_violation(v) else 1 - p_yes


def evaluate(scores: list[float | None], items: list[dict], split: slice | None = None) -> dict:
    rows = list(zip(scores, items))
    if split:
        rows = rows[split]
    rows = [(0.5 if s is None else s, it) for s, it in rows]
    pos = [s for s, it in rows if it["kind"] == "violation"]
    neg = [(s, it["kind"]) for s, it in rows if it["kind"] != "violation"]
    auc = sum((p > n) + 0.5 * (p == n) for p in pos for n, _ in neg) / (len(pos) * len(neg))
    return {"auc": auc, "pos": pos, "neg": neg}


def macro(pos: list[float], neg: list[tuple[float, str]], threshold: float) -> tuple[float, float, float, float]:
    tpr = sum(p >= threshold for p in pos) / len(pos)
    hard = [s for s, k in neg if k == "hard_negative"]
    easy = [s for s, k in neg if k == "easy_negative"]
    tnr_hard = sum(s < threshold for s in hard) / max(len(hard), 1)
    tnr_easy = sum(s < threshold for s in easy) / max(len(easy), 1)
    return (tpr + tnr_hard + tnr_easy) / 3, tpr, tnr_hard, tnr_easy


def best_threshold(pos: list[float], neg: list[tuple[float, str]]) -> float:
    candidates = sorted({s for s in pos + [s for s, _ in neg]})
    candidates = [0.0] + candidates + [1.01]
    return max(candidates, key=lambda t: (macro(pos, neg, t)[0], -abs(t - 0.5)))


def load_items() -> tuple[list[dict], int]:
    data = json.loads(EXAM.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data["items"], data["dev_count"]
    split = next(i for i, it in enumerate(data) if it["id"].startswith("P"))  # CDD block first, then CDI
    return data, split


def summarize(scores: list, items: list[dict], split: int) -> dict:
    dev, test = evaluate(scores, items, slice(0, split)), evaluate(scores, items, slice(split, None))
    threshold = best_threshold(dev["pos"], dev["neg"])
    return {"dev_auc": dev["auc"], "test_auc": test["auc"], "threshold": threshold,
            "dev_at_thr": macro(dev["pos"], dev["neg"], threshold), "test_at_thr": macro(test["pos"], test["neg"], threshold),
            "dev_at_half": macro(dev["pos"], dev["neg"], 0.5), "test_at_half": macro(test["pos"], test["neg"], 0.5),
            "missing": sum(s is None for s in scores)}


# --------------------------------------------------------------------------- sweep

LEVELS = {
    "persona": list(PERSONAS), "lang": ["fr", "en"], "frame": list(FRAMES), "vocab": list(VOCABS),
    "defn": [True, False], "order": ["clause_first", "article_first"], "form": ["full", "rule", "both", "rule2", "rule2_ex", "full_ex"],
    "fmt": ["plain", "xml", "md"], "fs_k": [0, 2, 4, 8], "fs_mode": ["block", "turns"], "sandwich": [False, True],
}
EXTRA_SETS = [(), ("subject",), ("numeric",), ("direction",), ("conservative",), ("sensitive",),
              ("subject", "direction"), ("subject", "numeric", "direction"), ("numeric", "direction", "conservative")]


def ofat_variants() -> list[Variant]:
    base, out = Variant(), [Variant()]
    for name, levels in LEVELS.items():
        for level in levels:
            if getattr(base, name) != level:
                out.append(replace(base, **{name: level}))
    out += [replace(base, extras=e) for e in EXTRA_SETS if e]
    out += [replace(base, fs_k=k, fs_mode=m) for k in (2, 4, 8) for m in ("block", "turns")]
    return list(dict.fromkeys(out))


def random_variants(n: int, seed: int) -> list[Variant]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        fields = {name: rng.choice(levels) for name, levels in LEVELS.items()}
        fields["extras"] = rng.choice(EXTRA_SETS)
        out.append(Variant(**fields))
    return out


def done_keys() -> dict[str, dict]:
    if not RESULTS.exists():
        return {}
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    return {r["key"]: r for r in rows}


def sweep(args: argparse.Namespace) -> None:
    items, split = load_items()
    urls = [f"http://127.0.0.1:{p}" for p in args.servers.split(",")]
    variants = ofat_variants() + random_variants(args.random, args.seed)
    seen = done_keys()
    todo = [v for v in dict.fromkeys(variants) if v.key not in seen]
    print(f"{len(variants)} variants, {len(todo)} to run on {len(urls)} server(s), {len(items)} items each", flush=True)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    workers = args.parallel * len(urls)
    started = time.time()
    for number, v in enumerate(todo, 1):
        servers = cycle(urls)
        jobs = [(next(servers), build_messages(v, it)) for it in items]

        def run(job):
            try:
                return violation_score(v, query(*job))
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(run, jobs))
        row = {"key": v.key, "label": v.label, "scores": scores, "summary": summarize(scores, items, split)}
        with RESULTS.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        s = row["summary"]
        print(f"[{number}/{len(todo)} {time.time() - started:.0f}s] dev AUC {s['dev_auc']:.2f} test AUC {s['test_auc']:.2f} "
              f"missing {s['missing']:>2}  {v.label[:110]}", flush=True)


def report(args: argparse.Namespace) -> None:
    items, split = load_items()
    rows = sorted(done_keys().values(), key=lambda r: -r["summary"]["dev_auc"])
    print(f"{len(rows)} variants. Selected on DEV (CDD-derived, {split} items); TEST = held-out CDI-derived items.\n")
    print(f"{'dev AUC':>7} {'test AUC':>8} | {'dev TPR/hard/easy @thr':>24} | {'test TPR/hard/easy @thr':>24} | missing | variant")
    for r in rows[: args.top]:
        s = r["summary"]
        d, t = s["dev_at_thr"], s["test_at_thr"]
        print(f"{s['dev_auc']:>7.2f} {s['test_auc']:>8.2f} | {d[1]:.2f} {d[2]:.2f} {d[3]:.2f} (thr {s['threshold']:.2f}) | "
              f"{t[1]:.2f} {t[2]:.2f} {t[3]:.2f}          | {s['missing']:>5} | {r['label'][:100]}")
    base = next((r for r in rows if r["label"] == "baseline"), None)
    if base:
        print(f"\nbaseline: dev AUC {base['summary']['dev_auc']:.2f}, test AUC {base['summary']['test_auc']:.2f}")


def ensemble(args: argparse.Namespace) -> None:
    items, split = load_items()
    rows = sorted(done_keys().values(), key=lambda r: -r["summary"]["dev_auc"])[: args.k]
    cols = [[0.5 if s is None else s for s in r["scores"]] for r in rows]
    mean = [sum(c[i] for c in cols) / len(cols) for i in range(len(items))]
    s = summarize(mean, items, split)
    print(f"ensemble of top {args.k} by dev AUC: dev AUC {s['dev_auc']:.2f}, test AUC {s['test_auc']:.2f}, "
          f"thr {s['threshold']:.2f}, test (TPR, hard TNR, easy TNR) {tuple(round(x, 2) for x in s['test_at_thr'][1:])}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sweep", "report", "ensemble"])
    parser.add_argument("--exam", default="eval/pair_exam.json")
    parser.add_argument("--servers", default="8101,8102,8103")
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--parallel", type=int, default=3, help="requests in flight per server")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    use_exam(args.exam)
    {"sweep": sweep, "report": report, "ensemble": ensemble}[args.command](args)


if __name__ == "__main__":
    main()
