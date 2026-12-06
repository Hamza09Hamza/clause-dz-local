# Evaluation — local contract-defect detection

Goal: with open models only, find the clauses of an Algerian employment contract that fail the
supplied law (Law 90-11, Decree 26-01) and ground each finding in the right article, about as
well as a frontier model reviewing the same three files.

## Test set and scoring

| Contract | Role | Reference |
|---|---|---|
| `context/cdd_directeur.txt` (synthetic copy of a real CDD template: same defects, invented names, numbers and places) | tuning set | `eval/gold_cdd.json`: 9 legal defects (weights 1–3, total 19), 7 drafting defects, 8 known false-positive traps |
| `eval/contracts/cdi_comptable.txt` (synthetic CDI) | **held-out**: written after tuning | `eval/gold_cdi.json`: 10 planted legal defects (total 24), 3 drafting defects, 6 compliant clauses that must not be flagged |

`eval/score_audit.py` counts a legal defect as **grounded** only when a finding matches it *and*
cites an acceptable article (code-verified chunk id). It also reports drafting defects found,
known false positives, and unmatched findings (reviewed by hand). Every configuration was run
twice (results vary run to run); `eval/summarize.py` prints the table below from `output/runs/`
(saved reports are not part of this repository).

**Provenance of the CDD scores.** All CDD runs below were made on the original contract, a real
template that is not published. `context/cdd_directeur.txt` is a reworded synthetic copy with the
same defects, and `eval/gold_cdd.json` is its answer key. The saved reports were re-scored against
that answer key and gave the same numbers (the only change: one finding per gpt-oss run quoted the
original employee's name and is now unmatched). **A fresh run on the synthetic contract is
pending.** The same applies to the decision exams below: `eval/pair_exam.json` and
`eval/unit_exam.json` were measured on the original clauses and now carry the synthetic clauses
in their place, not yet re-run.

## Results (mean of runs)

| Configuration | CDD legal grounded | CDD weighted | CDD drafting | CDD known FP | CDI legal grounded | Minutes (A100) |
|---|---|---|---|---|---|---|
| Original clause-by-clause pipeline, Qwen3-14B | 1–2 / 9 | 3–6 / 19 | — | — | — | — |
| **Hunter v11, gpt-oss-20b** (`--samples 2 --votes 3 --holistic 2 --sweep --unanimous`) | **7.0 / 9** | **16 / 19** | **7 / 7** | 1.0 | **9.5 / 10** | **6** |
| Hunter v11, Qwen3-32B-AWQ (same flags) | 6.0 / 9 | 15 / 19 | 7 / 7 | 0.5 | 9.5 / 10 | 22–33 |
| Hunter v10, Qwen3-32B (majority vote) | 6.5 / 9 | 16 / 19 | 5.5 / 7 | 1.0 | 9.5 / 10 | 16–22 |
| Hunter v9 (first with sweep), Qwen3-32B | 8 / 9 (1 run) | 18 / 19 | 7 / 7 | 2 | — | 21 |
| Hunter v11 without the article sweep | 5.0 / 9 | 13 / 19 | 4.5 / 7 | 1.0 | — | ~12 |
| Hunter v10, Gemma-4-31B (QAT int4) | 6.0 / 9 | 15 / 19 | 7 / 7 | 1.0 | — | 46 |
| Hunter v9, Qwen3.8-27B-FP8 | 6 / 9 | 16 / 19 | 5 / 7 | 1 | — | 48 |
| Hunter v11, Mistral Small 3.2 24B (AWQ) | 4 / 9 (1 run) | 12 / 19 | 5 / 7 | 1 | 4 / 10 | 160 |
| Cross-examination: Qwen3-32B generates, Gemma-4-31B verifies | 5.5 / 9 | 14 / 19 | 6 / 7 | **0** | — | 48 |
| Hunter v6, **Qwen3-8B Q4 on the M1 Pro** (no sweep, 1 vote) | 6 / 9 | 15 / 19 | 5 / 7 | 3 | — | 60 (M1) |
| Hunter v11, **Qwen3.5-9B Q5 on the M1 Pro** (no sweep, 1 vote, 1 holistic) | 5 / 9 | 14 / 19 | 6 / 7 | **0** | — | 268 (M1) |
| LQ.AI playbook method, playbook **hand-written** by us (biased: written after seeing both answer keys) | 8 / 9 | 18 / 19 | 1 / 7 | 0 | 10 / 10 | 1 |
| LQ.AI playbook method, playbook **generated from the law** (fair) | 3 / 9 | 7 / 19 | 1.5 / 7 | 0 | 3 / 10 | <1 |

### Full-read ("read like Claude": whole law + whole contract in one context, no retrieval)

`python -m legal_rag.fullread`: the French text of the 156 applicable articles (keyed by their real
numbers, `[A41]` = Art. 41) and the complete contract in one prompt, one reasoning pass; only the
verbatim-quote and citation checks are kept. Two runs each, 2026-10-05.

| Model | CDD 1 read | CDD 3 reads pooled | CDI 1 read | Minutes |
|---|---|---|---|---|
| gpt-oss-20b (reasoning high) | 2.5 / 9 | 5 / 9 (14/19) | 5.5 / 10 | 3–4 |
| Gemma-4-31B | 4.5 / 9 | 4 / 9 | 8.5 / 10 | 3–4 |
| Qwen3-32B-AWQ | 3 / 9 | 4 / 9 | 7.5 / 10 | 2–7 |

Variants that did worse: whole JO including unrelated instruments (1/9), original Arabic text
(Gemma 2–4/9, gpt-oss 2–3/9), forced per-clause table inside the single read (0–1/9, invalid JSON).
Abstract keys (`[K18]` for an unrelated position) cost about 2 grounded defects per run: the models
cite neighbouring article numbers.
Full-read never found L5, L8 or L9; it makes no false positives but stops after the 3–5 most
obvious defects. The pipeline (7/9) stays ahead: splitting the work is what gives small models
recall, not what loses the subtle defects.

### Typed decision gate (Clef-Flash 9B)

`eval/decision_exam.py` evaluates one contract clause against one retrieved article without
generating text. The exam has 74 pairs: 19 violations, 36 retrieval-like hard negatives and 19
easy unrelated negatives. Clef-Flash ran in BF16 on one L4 (18.9 GB VRAM), at about 0.30 seconds
per pair with the reference Torch kernels.

| Schema / policy | True violations retained | Negative pairs retained | Purpose |
|---|---:|---:|---|
| Generic four-way choice, threshold tuned for zero FP | 16 / 19 | 0 / 55 | High-precision baseline |
| Operative-effect choice, threshold tuned for zero FP | 16 / 19 | 0 / 55 | Better ranking (AUROC 0.920) |
| Article-routed doctrine, English, zero-FP threshold | 17 / 19 | 0 / 55 | Recovers conditional final-pay withholding |
| Article-routed bilingual max, score >= 0.50 | 16 / 19 | 0 / 55 | Priority-review band |
| **Article-routed bilingual max, score >= 0.30** | **19 / 19** | **11 / 55** | High-recall gate before the verifier |
| Counterfactual bilingual max, score >= 0.35 | 16 / 19 | 0 / 55 | New high-precision band |
| **Counterfactual bilingual max, score >= 0.20** | **19 / 19** | **8 / 55** | New selected high-recall gate |

The selected prototype policy therefore sends 27/74 pairs to the slower legal verifier and
rejects 47/74 (63.5%) while preserving every labelled violation in this small exam. Sixteen
of the retained pairs fall in a `priority_review` band with no false positives here; the other
11 contain the three subtle positives and eight negatives. The fixed 0.20 and 0.35 thresholds
were chosen after inspecting this exam and are not a production calibration.

The counterfactual schema asks whether literal enforcement of the clause necessarily violates
the provision **or concretely authorizes an unlawful application**. This distinction raised the
open-ended availability clause enough to survive the recall gate. A French-only counterfactual
run had AUROC 0.992; bilingual `max` was used for recall. Two other experiments were rejected:
law-only contrast examples reduced recall, and a four-question mechanism decomposition achieved
17/19 at zero false positives but pushed the subtle availability clause down. An adversarial
employee-challenge/employer-defense schema reached 17/19 at zero false positives and remains a
promising verifier prompt, but did not beat the counterfactual gate for recall.

The decisive improvement was not a longer prompt. Each law article can carry a versioned
`review guide` describing indirect ways its protection can be defeated. Only the guide for the
retrieved article is shown to the decision model. A global list of doctrines raised too many
unrelated scores. See `eval/article_review_guidance.json`, `eval/decision_policy.py`, and the
saved results under `output/decision_exam/` (not included in this repository). The selected
artifact was `output/decision_exam/clef-counterfactual-policy.json`.

OCR on the Law 90-11 scan (`scripts/score_ocr.py`): Apple Vision 156/158 article headings and 7/7
key facts; Tesseract 132/158 and 5/7; Docling + EasyOCR (Arabic) 17/158 and 2/7. PaddleOCR-VL and
MinerU could not be brought up in the time available (dependency conflicts, cloud-first defaults).

## What moved the score

1. **Clean law text** (Apple Vision OCR instead of Tesseract): Art. 41 and others were missing.
2. **Law cards**: each Arabic article translated into French with a one-line rule and an
   applicability flag, built once by the strongest model. Removes the unrelated instruments of the
   Journal officiel and lets every model reason in the contract's language.
3. **Rules layer**: the model extracts figures, code compares them (SNMG, probation, leave, CDD
   term/reason, hours). Deterministic, never sent to a verifier.
4. **Verifier with explanation before verdict** — the single largest fix (the verifier was
   explaining a violation and then answering "rejected").
5. **Self-consistency + votes**: two independent checks per clause, three verifier votes;
   unanimous → finding, majority → "points to review".
6. **Article-by-article sweep** (law first): +1 defect on average.
7. **Verbatim-quote requirement and consolidation**: removes invented clause references and merges
   duplicates.

Retrieval is not the bottleneck: with French law cards, plain embeddings retrieve a grounding
article for 17/18 reference defects in the top 8; Qwen3-Reranker-0.6B does not improve this
(14/18 at top-8, 17/18 at top-16) — `eval/retrieval_bench.py`.

## Remaining gaps

- Subtle "spirit of the law" defects (employer decisions overriding the law; open-ended
  availability) must remain in the review band; the decision gate must not be treated as the
  final legal judge.
- Corpus gaps: social-security and data-protection law are not in the corpus, so those clauses
  can only be reported as "not assessable" (correct behaviour).
- The CDI defects are planted and blunter than real-world drafting; a lawyer-annotated set of real
  contracts is the next evaluation step.
- Index reproducibility: all results use the shipped `legal-rag/legal.db`, the reference index
  (240 chunks, matching `legal-rag/cards.json`). Rebuilding it from `corpus.json` today produces
  100 chunks, because the OCR of the Arabic Law 90-11 scan comes out differently; the cause has
  not been investigated yet. Use the shipped index to reproduce the numbers above.
- Speed: the full configuration takes about 6 min per contract on one A100 with gpt-oss-20b and
  20–30 min with Qwen3-32B (dominated by thinking tokens); without the sweep ~12 min. The typed gate is fast, but end-to-end savings still need
  measurement after it is inserted between retrieval and verification.
