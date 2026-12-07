# Clause DZ Local

Local auditing of Algerian employment contracts, with two analysis modes: a **generative defect
hunter** for thorough review and a **Clef-Flash typed-decision fast path** for quick screening.
The Clef work also evaluates a high-recall gate for selecting clause/article pairs before a
slower verifier.

You supply a contract and legal texts (here Law 90-11 on labour relations and the Journal officiel
of 8 January 2026). The hunter generates and verifies candidate legal and drafting defects;
Clef-Flash scores predefined legal choices instead of generating free-text answers, with Python
rendering the fast-path report. The hunter validates article IDs and verbatim contract quotations;
the fast path links decisions to retrieved articles and contract excerpts. The runtime uses local
model servers; contracts and reports stay on your machine. The historical evaluation provenance
is described below.

It is a research prototype and a decision-support tool, not legal advice.

## Results

The defect hunter was evaluated end to end on two contracts with hand-written answer keys;
Clef-Flash was evaluated separately on a 74-pair clause/article decision exam. These measure
different tasks, so their recall numbers are not a head-to-head comparison. Configurations,
scoring rules and limitations are in [EVALUATION.md](EVALUATION.md).

### Defect hunter: end-to-end contract review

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

### Clef-Flash: typed decision gate

[Clef-Flash 9B](src/legal_rag/clef_audit.py) returns probabilities over typed choices: necessary
violation, an unlawful application authorized by the clause, compliant, unrelated, or insufficient
evidence. The selected exam policy sums the two violation probabilities for each language and
takes the maximum of the English and French scores. Article-specific review guides help it
recognize indirect conflicts.

The exam contains **19 labelled violations and 55 negatives** (36 retrieval-like hard negatives
and 19 easy unrelated pairs):

| Counterfactual bilingual-max policy | Labelled violations retained | Negative pairs retained | Intended use |
|---|---:|---:|---|
| Score >= 0.20: high-recall gate | **19 / 19** | **8 / 55** | Keep candidates for a slower verifier |
| Score >= 0.35: high-precision band | **16 / 19** | **0 / 55** | Prioritize review; this band still misses 3 violations |

The high-recall gate keeps **27 / 74 pairs** and rejects **47 / 74 (63.5%)**. The high-precision
band is a subset of those retained pairs. Clef-Flash ran in **BF16 on one L4, using 18.9 GB VRAM,
at about 0.30 seconds per pair per schema** with the reference Torch kernels. Bilingual scoring
requires both language schemas; that figure is not a complete bilingual audit time or a measured
Q4 laptop latency.

**These thresholds were chosen on the same 74-pair exam.** The measurements used clauses from
the original, unpublished contract. The published exam now contains reworded synthetic clauses;
it has not been re-run on them. These are development results, not held-out calibration or
certified legal accuracy. Raw decision outputs are not shipped; see the recorded results in
[EVALUATION.md](EVALUATION.md#typed-decision-gate-clef-flash-9b) and the scoring/routing code in
[decision_exam.py](eval/decision_exam.py) and [decision_policy.py](eval/decision_policy.py).

The repository also implements **Clef-only and Clef-plus-Python contract audits**, including the
browser fast path. It records no end-to-end accuracy or timing results for those paths, and no
measured hunter speedup from inserting the gate. The pair-exam results do not establish either.

## Two modes

| | Defect hunter | Clef fast path |
|---|---|---|
| Decisions and reporting | Generative clause checks, whole-contract passes, optional article sweep, verifier votes and generated explanations | Typed decisions; Python writes the report. `clef-only` uses Clef findings; `full` and the browser add Python legal/drafting checks |
| Speed | Measured ~6 min/contract with gpt-oss-20b on an A100; ~60 min with Qwen3-8B Q4 on an M1 Pro | Seconds-scale **pair screening** (~0.30 s/pair/schema in BF16 on L4); complete contract latency is not reported |
| Hardware | A100 for the best measured setup; a quantized model also runs on Apple silicon | L4 for the BF16 exam; local `llama.cpp` Clef-Flash Q4_K_M for the browser/CLI. The browser needs no embedding or generative chat server |
| Recall and precision evidence | 7/9 grounded CDD defects and 9.5/10 held-out CDI defects with gpt-oss-20b; false-positive counts and other setups in EVALUATION.md | On the development exam: 19/19 positives plus 8/55 negatives at the recall gate; 16/19 plus 0/55 at the precision band. Whole-contract recall/precision is unmeasured |
| When to use | A deeper review across clauses and applicable articles, including missing-content checks | A quick screen of retrieved pairs, or a candidate gate before stronger verification; omissions still need a separate whole-contract pass |

The fast path replaces generative pair judgments and free-text report generation in its own audit
workflow. As a gate, Clef would complement the hunter by filtering retrieved pairs before expensive
verification. **The existing hunter command does not call that gate**; `decision_policy.py`
implements it over saved exam scores. Clef's pair classifier does not replace the hunter's
whole-contract review or article sweep.

The runnable paths deliberately differ from the BF16 gate experiment:

- [clef_audit.py](src/legal_rag/clef_audit.py) offers `clef-only` and `full`, retrieves through the
  hunter's embedding-based law index, and calls `/v1/systemone`. Both CLI modes currently use
  French-only decisions by default.
- [fast_audit.py](src/legal_rag/fast_audit.py), called by the
  [browser server](src/legal_rag/web_app.py), reuses cached law text/cards for known sources,
  shortlists articles with lexical retrieval, and makes one French Clef decision per pair.
  It combines those decisions with Python legal/drafting checks and template-based explanations.
- The runnable paths use a **0.50 normal threshold and a 0.10 threshold for selected wording-routed
  cases**, rather than the exam's bilingual 0.20/0.35 policy. Decisions can be cached in
  `.legal-rag/clef_decisions.json`; cached response times are not fresh inference measurements.
  Some Python checks depend on the sample contract's article layout and need evaluation on new
  contracts.

## How it works

The generative defect hunter follows these stages; the Clef alternatives are described above.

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

### Clef fast path: browser

After copying the shipped index above, start the local interface:

```bash
brew install poppler tesseract tesseract-lang llama.cpp  # macOS prerequisites
./scripts/start_legal_lens.sh
```

Open **http://127.0.0.1:8765**. The launcher starts or reuses Clef-Flash Q4_K_M on loopback port
8082, downloading its GGUF weights through `llama-server -hf` when needed. Use
**Essayer les 3 fichiers du dossier context** for the included public laws and synthetic CDD, or
supply your own files. This path needs neither the Qwen chat model nor the embedding server.
`LLAMA_SERVER=/path/to/llama-server` overrides the launcher's default Homebrew executable.

### Clef fast path: CLI

The CLI uses embedding retrieval. In separate terminals, start Clef and the embedding server
(the embedding GGUF is downloaded by `scripts/download_models.sh`):

```bash
# Terminal 1: Clef typed-decision server (same model and settings as the browser launcher)
llama-server -hf ggml-org/Clef-Flash-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8082 --ctx-size 4096 \
  --batch-size 2048 --ubatch-size 2048 --parallel 1 --n-gpu-layers 99 --threads 8

# Terminal 2: retrieval only; no generative chat server is required
llama-server --model models/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --host 127.0.0.1 --port 8081 --embedding --pooling last \
  --ubatch-size 8192 --ctx-size 8192

# Terminal 3: choose an audit mode; each writes JSON and Markdown
PYTHONPATH=src python3 -m legal_rag.clef_audit clef-only context/cdd_directeur.txt \
  --clef-url http://127.0.0.1:8082 --embedding-url http://127.0.0.1:8081 \
  --output output/clef-only.json

# Alternatively, add Python legal and drafting checks
PYTHONPATH=src python3 -m legal_rag.clef_audit full context/cdd_directeur.txt \
  --clef-url http://127.0.0.1:8082 --embedding-url http://127.0.0.1:8081 \
  --output output/clef-full.json
```

### Defect hunter on a Mac (Apple silicon)

```bash
brew install poppler tesseract tesseract-lang llama.cpp
./scripts/download_models.sh          # Qwen3-8B Q4 (chat) + Qwen3-Embedding-0.6B (retrieval), into models/
./scripts/start_local_models.sh       # chat on 127.0.0.1:8080, embeddings on 127.0.0.1:8081

PYTHONPATH=src python3 -m legal_rag.hunter hunt context/cdd_directeur.txt \
  --workers 1 --timeout 7200 --holistic 1 --output output/audit.json
./scripts/stop_local_models.sh
```

Expect about an hour per contract with this generative configuration.

### Defect hunter on a GPU server (the configuration measured on an A100)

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
- **Speed.** The hunter takes about 6 minutes per contract on an A100 with gpt-oss-20b and about
  an hour with Qwen3-8B Q4 on an M1 Pro. Clef's ~0.30 s figure is a BF16 pair/schema measurement;
  complete fast-audit latency and the hunter's savings from a gate remain unmeasured.
- **Not legal advice.** Every finding needs review by a qualified person.

## Models

| Model | Used for | License |
|---|---|---|
| Qwen3-8B (GGUF Q4_K_M) | local analysis on a laptop | Apache-2.0 |
| Qwen3-Embedding-0.6B (GGUF Q8_0) | retrieval | Apache-2.0 |
| Clef-Flash 9B (BF16 exam; GGUF Q4_K_M runtime) | typed decision gate evaluation, Clef-only/plus-Python CLI and browser fast path | Apache-2.0 |
| gpt-oss-20b | best measured configuration (GPU) | Apache-2.0 |

Model weights are downloaded separately and are not part of this repository; keep their licenses
and notices if you redistribute them.

## Repository layout

```text
src/legal_rag/   ingestion, retrieval, defect hunter, Clef audits, CLI and local web server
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
