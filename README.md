# Clause DZ Local

Audits an Algerian employment contract against the law it must follow, on your own machine.
You give it a contract and the legal texts (here Law 90-11 on labour relations and the
Journal officiel of 8 January 2026); it returns the clauses that break the law and the drafting
defects. Each finding cites the article it relies on, and the code checks that the cited article
exists in the index and that the quoted clause appears word for word in the contract. Contracts,
laws, models and reports never leave the machine.

It is a research prototype and a decision-support tool, not legal advice.

## Results

Two contracts with hand-written answer keys. All configurations, the scoring rules and the
limitations are in [EVALUATION.md](EVALUATION.md).

| Setup | Tuning contract (CDD): legal defects found with the right article | Held-out contract (CDI) | Drafting defects (CDD) | Time per contract |
|---|---|---|---|---|
| Defect hunter, gpt-oss-20b on one A100 | 7 / 9 (weighted 16 / 19) | 9.5 / 10 | 7 / 7 | ~6 min |
| Defect hunter, Qwen3-8B Q4 on a MacBook M1 Pro | 6 / 9 (weighted 15 / 19) | not run | 5 / 7 | ~60 min |
| Starting point: clause-by-clause RAG, Qwen3-14B | 1–2 / 9 | not run | not run | — |

The CDI answer key was written after tuning stopped. With two contracts, these numbers show the
method works on these cases, not that it generalises.

The CDD scores come from runs on the original contract, a real template that is not published.
They were re-scored against the answer key of its synthetic copy (`context/cdd_directeur.txt`,
same defects, reworded) and did not change. A fresh run on the synthetic contract is pending.

### Fast path: typed decision gate (Clef-Flash)

Alongside the defect hunter, the browser interface uses `Clef-Flash` (9B), which answers
typed questions instead of generating text. For each clause/article pair it returns a
violation score; pairs below a threshold are dropped before any slower verification.

| Policy | Labelled violations kept | Negative pairs kept | Speed |
|---|---|---|---|
| Counterfactual, bilingual max, score >= 0.20 (high recall) | 19 / 19 | 8 / 55 | ~0.3 s per pair (BF16, one L4) |
| Counterfactual, bilingual max, score >= 0.35 (high precision) | 16 / 19 | 0 / 55 | same |

On this 74-pair exam the high-recall gate discards 47 pairs (64%) while keeping every
labelled violation. The thresholds were chosen on this same exam, and the exam was measured
on clauses from the original contract, so treat them as a prototype setting, not a
calibration. Details: [EVALUATION.md](EVALUATION.md#typed-decision-gate-clef-flash-9b),
design: [ARCHITECTURE.md](ARCHITECTURE.md).

## How it works

1. **Ingest.** Text from PDF/DOCX/TXT, with OCR for scans (Apple Vision on macOS, otherwise
   Tesseract with Arabic and French). Laws are split into articles with stable IDs and page numbers,
   stored in SQLite with full-text search and embeddings.
2. **Law cards.** Once per corpus, a model writes for each article a French translation, a one-line
   rule and whether it applies to employment contracts.
3. **Hunt.** A rules layer has the model extract figures (salary, probation, leave, hours, CDD term)
   and compares them with the law in code. Model passes then check each clause against the articles
   retrieved for it, the whole contract against the law, and (with `--sweep`) every applicable
   article against the contract.
4. **Verify.** Verifier votes keep or drop each candidate (`--unanimous`: all votes must agree;
   otherwise the finding goes to "points to review"). Findings whose article ID is unknown or whose
   quote is not in the contract are dropped.
5. **Report.** JSON and Markdown: violations, drafting defects, points to review, and points that
   depend on law outside the corpus.

## Quick start

Requirements: Python 3.11+, Poppler (`pdftotext`, `pdftoppm`), Tesseract and `llama.cpp`.
The repository ships a prebuilt index and law cards for the included laws; copy them to the
working folder the tools read by default:

```bash
mkdir -p .legal-rag
cp legal-rag/legal.db legal-rag/cards.json legal-rag/card_vectors.json .legal-rag/
```

The shipped `legal-rag/legal.db` is the reference index (240 chunks, matching the law cards).
Rebuilding it from `corpus.json` currently produces fewer chunks (100 vs 240) because the OCR of
the Arabic scan differs, so use the shipped index to reproduce the results.

### On a Mac (Apple silicon)

```bash
brew install poppler tesseract tesseract-lang llama.cpp
./scripts/download_models.sh          # Qwen3-8B Q4 (chat) + Qwen3-Embedding-0.6B (retrieval), into models/
./scripts/start_local_models.sh       # chat on 127.0.0.1:8080, embeddings on 127.0.0.1:8081

PYTHONPATH=src python3 -m legal_rag.hunter hunt context/cdd_directeur.txt \
  --workers 1 --timeout 7200 --holistic 1 --output output/audit.json
./scripts/stop_local_models.sh
```

Expect about an hour per contract. A small browser interface is also available:
`./scripts/start_legal_lens.sh` opens `http://127.0.0.1:8765` (loopback only). Its fast path uses
lexical retrieval, the Clef-Flash model for one-pass decisions and Python rules; the button
**Essayer les 3 fichiers du dossier context** runs it on the included laws and sample CDD.

### On a GPU server (the configuration measured on an A100)

```bash
pip install vllm
vllm serve openai/gpt-oss-20b --host 127.0.0.1 --port 8000 --served-model-name gpt-oss-20b &
llama-server --model models/Qwen3-Embedding-0.6B-Q8_0.gguf --host 127.0.0.1 --port 8081 \
  --embedding --pooling last --ubatch-size 8192 --ctx-size 8192 &

PYTHONPATH=src python3 -m legal_rag.hunter hunt context/cdd_directeur.txt \
  --chat-url http://127.0.0.1:8000 --chat-model gpt-oss-20b --workers 16 \
  --samples 2 --votes 3 --holistic 2 --sweep --unanimous --output output/audit.json
```

`scripts/colab/serve_vllm.sh` does the vLLM part on Google Colab. The servers listen on
127.0.0.1 only; reach them through an SSH tunnel.

### Your own laws and contracts

```bash
PYTHONPATH=src python3 -m legal_rag bootstrap corpus.json          # (re)build the index from the manifest
PYTHONPATH=src python3 -m legal_rag ingest path/to/law.pdf \
  --title "Authoritative title" --authority "Issuing authority" --publication-date 2026-01-08
PYTHONPATH=src python3 -m legal_rag.hunter build-cards --chat-url URL --chat-model NAME --workers 16
```

`corpus.json` lists the sources and their dates (ISO `YYYY-MM-DD`). The `retrieve` and `audit`
commands take `--as-of DATE` and keep only law in force at that date; the defect hunter uses every
article its law cards mark as applicable. Set `effective_from`/`effective_to` only once verified;
otherwise the publication date is used. `--no-embeddings` ingests without the embedding server;
run `python3 -m legal_rag embed` later.

## Evaluate

```bash
python3 eval/score_audit.py output/audit.json --gold eval/gold_cdd.json --verbose
python3 eval/score_audit.py output/cdi.json --gold eval/gold_cdi.json --verbose
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

A legal defect counts only when a finding matches it and cites an acceptable article.

## Limitations

- **Two-contract test set.** The CDD is a reworded synthetic copy of a real template (same
  defects; names, numbers and places invented); the CDI is synthetic with planted defects. A lawyer-annotated set
  of real contracts is the next evaluation step.
- **Corpus.** Only Law 90-11 and one Journal officiel issue. Clauses that depend on other law
  (social security, data protection) are reported as not assessable.
- **Subtle defects** (employer decisions overriding the law, open-ended availability) are found
  inconsistently and should stay in the review band.
- **Speed.** About 6 minutes per contract on an A100 with gpt-oss-20b; about an hour on a laptop.
- **Not legal advice.** Every finding needs review by a qualified person.

## Models

| Model | Used for | License |
|---|---|---|
| Qwen3-8B (GGUF Q4_K_M) | local analysis on a laptop | Apache-2.0 |
| Qwen3-Embedding-0.6B (GGUF Q8_0) | retrieval | Apache-2.0 |
| Clef-Flash (GGUF Q4_K_M) | fast decisions in the browser interface | Apache-2.0 |
| gpt-oss-20b | best measured configuration (GPU) | Apache-2.0 |

Model weights are downloaded separately and are not part of this repository; keep their licenses
and notices if you redistribute them.

## Repository layout

```text
src/legal_rag/   ingestion, retrieval, defect hunter, CLI and local web server
eval/            answer keys, the synthetic CDI, scoring and benchmark scripts
tests/           unit tests (chunking, citation validation, store, decision exam)
scripts/         model download/start/stop, vLLM helper, OCR benchmark
web/             the browser interface
context/         the two laws (public texts) and the synthetic sample CDD
legal-rag/       prebuilt index and French law cards for the included laws
```

[ARCHITECTURE.md](ARCHITECTURE.md) describes the design and the road to production.

## License

Apache-2.0, see [LICENSE](LICENSE). The two laws in `context/` are public official texts.
