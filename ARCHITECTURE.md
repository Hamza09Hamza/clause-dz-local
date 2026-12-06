# Local Legal Contract Intelligence Architecture

## Prototype boundary

This prototype proves the complete evidence path on one workstation:

1. Extract French or Arabic text from PDF, DOCX, or text files.
2. OCR scanned pages locally when native PDF text is absent.
3. Split legal instruments at article boundaries while retaining page provenance.
4. Store source metadata, text chunks, dates, and vectors in SQLite.
5. Retrieve evidence with reciprocal-rank fusion of full-text and semantic search.
6. Review contract clauses with a local instruction model.
7. Validate every model quotation against the indexed source text.
8. Downgrade conclusions whose citations cannot be verified.

The intended deployment sends no document text to an external service. The October 2026
performance experiments used a private, explicitly authorized Colab runtime and uploaded the
derived pair benchmark only; that runtime was terminated after the results were downloaded.

## Component boundaries

```text
Document intake
  -> extraction and OCR
  -> instrument and article segmentation
  -> provenance and temporal normalization
  -> lexical index + vector index
  -> retrieval and optional reranking
  -> bilingual typed decision gate + uncertainty routing
  -> clause review + coverage review
  -> citation validator
  -> JSON report / reviewer workflow
```

The model servers expose local HTTP interfaces. The application depends on those
interfaces, not on a particular model file. A production deployment can replace
`llama.cpp`, the embedding model, or the generation model independently.

## Evidence and temporal model

Every legal chunk has a stable ID, source identity, page range, optional article
label, publication date, effective interval, jurisdiction, language, authority,
and exact extracted text. Retrieval filters by the contract date before ranking.
When an effective date is missing, publication date is used only as a conservative
fallback and the report retains the uncertainty.

Official Gazette issues contain several instruments with different dates. The
prototype stores issue-level metadata. The production ingestion service must split
each issue into instruments and build amendment, repeal, exception, and dependency
relationships between provisions.

## Production evolution

### Corpus service

- Monitor authoritative publication channels and preserve immutable originals.
- Hash, timestamp, sign, and version every source and extraction result.
- Parse Gazette issues into distinct instruments in French and Arabic.
- Maintain an amendment graph and materialize the law effective on any date.
- Route low-confidence OCR and structural parsing to human verification.

### Retrieval service

- Replace brute-force SQLite vectors with Qdrant, pgvector, or another on-premises
  vector service when corpus size or concurrency requires it.
- Retain lexical retrieval for exact article numbers, names, and legal phrases.
- Add a dedicated multilingual reranker after measuring it on Algerian legal data.
- Retrieve both controlling provisions and linked amendments or implementing rules.

### Analysis service

- Separate factual contract extraction from legal assessment.
- Run deterministic checks for dates, amounts, arithmetic, and mandatory fields.
- After retrieval, score clause/article pairs with a typed decision model. Reject only the
  low-risk band; send both priority and uncertain bands to a generative verifier.
- Store article-specific review guides with the legal corpus. A guide describes general direct
  and indirect conflict patterns for one provision and is never itself a contract verdict.
- Run both French and English decision schemas and use the conservative maximum until a larger,
  lawyer-labelled calibration set supports a simpler policy.
- Use the language model for semantic comparison and explanation.
- Require citation validation before a finding can affect the overall status.
- Version prompts, models, quantization, corpus snapshots, and audit policies.

### Evaluation and governance

- Build a gold set reviewed by Algerian labor-law professionals.
- Measure retrieval recall, article identification, quotation accuracy, finding
  precision, severity calibration, and false reassurance rate independently.
- Block production releases that regress high-severity recall or citation accuracy.
- Record reviewer decisions as feedback, never as automatically trusted law.
- Keep immutable audit logs and role-based access to contracts and reports.

## Explicit non-goals of this prototype

- It does not claim the supplied corpus is complete or currently consolidated.
- It does not replace a lawyer or issue an authoritative legal opinion.
- It does not automatically accept Gazette publication date as every provision's
  legal effective date.
- It does not train or fine-tune a model on three documents.
- It does not expose the local model servers beyond loopback networking.

## Prototype decision-gate policy

The current experiment uses open-weight `Cloudflare/clef-flash` (9B) in BF16. For each retrieved
clause/article pair, the selected counterfactual schema distinguishes a necessary violation from
a clause that concretely authorizes at least one unlawful application; compliant, unrelated, and
insufficient-evidence cases remain separate. It runs the schema in English and French and combines
the two violation probabilities by `max`.

```text
score >= 0.35  -> priority review
0.20 <= score  -> review / stronger local verifier
score < 0.20   -> reject this pair (not the whole contract)
```

On the 74-pair development exam this retains all 19 labelled violations plus 8/55 negatives,
discarding 47 pairs before the expensive verifier. These thresholds are experimental. They were
selected on the same 74 pairs and must be recalibrated on contracts that were not used to design
the review guides or prompts. Missing-clause checks remain a separate article-to-whole-contract
task; a pair classifier cannot discover text that is absent.
