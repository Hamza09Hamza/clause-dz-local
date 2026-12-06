#!/usr/bin/env python3
"""Run the closed-world contract audit on a Colab GPU with Qwen3-14B-AWQ."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen3-14B-AWQ"
ROOT = Path("/content/legalrag")
PAYLOAD_PATH = ROOT / "colab-benchmark-payload.json"
OUTPUT_JSON = ROOT / "output" / "audit.json"
OUTPUT_MD = ROOT / "output" / "audit.md"


SYSTEM = """Tu es un moteur de détection d'erreurs dans un contrat de travail algérien.
Tu travailles en monde fermé : les seuls textes juridiques autorisés sont les extraits
fournis dans LEGAL_EVIDENCE. N'utilise aucune règle juridique mémorisée.

Le but n'est pas de commenter chaque clause. Signale uniquement les anomalies concrètes :
1. legal_conflict : contradiction directement démontrée par une disposition fournie ;
2. internal_contradiction : dates, chiffres ou formulations incompatibles dans le contrat ;
3. drafting_error : blanc, placeholder, mot manquant, texte incohérent ou mauvais copier-coller ;
4. missing_information : information indispensable au sens du contrat ou expressément
   requise par une disposition fournie ;
5. unverifiable : affirmation du contrat impossible à contrôler avec ces deux textes.

Contraintes strictes :
- Une conclusion juridique doit citer au moins un chunk_id existant et une courte citation
  exacte de ce chunk. Ne fabrique ni article, ni citation, ni identifiant.
- Une anomalie interne ou rédactionnelle cite contract_reference et contract_quote.
- Ne transforme pas un simple doute en violation. Explique les réserves de date.
- Fais néanmoins un balayage complet et explicite des thèmes suivants avant de répondre :
  identification des parties ; objet, motif et terme précis du CDD ; période d'essai ;
  salaire et SNMG à la date d'effet ; congé annuel ; durée/disponibilité du travail ;
  grève et service minimum ; rupture, faute grave, préavis et solde de tout compte ;
  hiérarchie loi/règlement/décisions de l'employeur ; cohérence des dates et montants ;
  placeholders, genre, mots manquants et copier-coller provenant d'un autre métier.
- Pour chaque montant ou durée du contrat, cherche une règle chiffrée contraire dans les preuves.
- Une citation juridique reste dans la langue originale de la preuve : ne la traduis pas.
- Fusionne les doublons. Maximum 18 anomalies, triées par impact.
- Réponds uniquement en JSON valide, sans markdown ni texte avant/après.
"""


OUTPUT_SHAPE = {
    "summary": {
        "material_errors": "integer",
        "scope_note": "string",
    },
    "findings": [
        {
            "id": "F-01",
            "category": "legal_conflict | internal_contradiction | drafting_error | missing_information | unverifiable",
            "severity": "critical | high | medium | low | informational",
            "title": "short string",
            "contract_reference": "string",
            "contract_quote": "exact short quote",
            "problem": "concise explanation",
            "legal_evidence": [
                {
                    "chunk_id": "existing id",
                    "article": "label from evidence",
                    "quote": "exact short quote",
                }
            ],
            "suggested_fix": "concise correction",
        }
    ],
    "not_assessed": ["items outside the supplied evidence"],
}


def evidence_block(item: dict) -> str:
    return "\n".join(
        [
            f"CHUNK_ID: {item['id']}",
            f"SOURCE: {item['title']}",
            f"PAGE: {item['page_start']}",
            f"ARTICLE: {item['article'] or 'non étiqueté'}",
            "TEXT:",
            item["text"],
        ]
    )


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def validate(report: dict, payload: dict) -> list[str]:
    evidence = {item["id"]: item for item in payload["legal_evidence"]}
    contract = {item["reference"]: item["text"] for item in payload["contract"]}
    errors: list[str] = []
    for finding in report.get("findings", []):
        identifier = finding.get("id", "unknown")
        reference = finding.get("contract_reference", "")
        contract_quote = finding.get("contract_quote", "")
        if reference not in contract:
            errors.append(f"{identifier}: unknown contract reference {reference!r}")
        elif contract_quote and contract_quote not in contract[reference]:
            errors.append(f"{identifier}: contract quote is not exact")
        if finding.get("category") == "legal_conflict" and not finding.get("legal_evidence"):
            errors.append(f"{identifier}: legal conflict has no evidence")
        for citation in finding.get("legal_evidence", []):
            chunk_id = citation.get("chunk_id", "")
            quote = citation.get("quote", "")
            if chunk_id not in evidence:
                errors.append(f"{identifier}: unknown chunk {chunk_id!r}")
            elif quote and quote not in evidence[chunk_id]["text"]:
                errors.append(f"{identifier}: legal quote is not exact in {chunk_id}")
    return errors


def canonicalize_legal_quotes(report: dict, payload: dict) -> None:
    """Replace translated/paraphrased quotes with the exact cited source chunk.

    The model decides relevance and cites an ID. Exact text is copied by code so
    the final report can never present a translation as a verbatim quotation.
    """
    evidence = {item["id"]: item for item in payload["legal_evidence"]}
    for finding in report.get("findings", []):
        for citation in finding.get("legal_evidence", []):
            source = evidence.get(citation.get("chunk_id", ""))
            if not source:
                continue
            quote = citation.get("quote", "")
            if quote not in source["text"]:
                citation["quote"] = source["text"][:700]
            citation["article"] = source["article"] or "non étiqueté"


def canonicalize_contract_quotes(report: dict, payload: dict) -> None:
    """Resolve whitespace-normalized quotes to their exact contract text and clause."""
    contract = {item["reference"]: item["text"] for item in payload["contract"]}
    for finding in report.get("findings", []):
        quote = str(finding.get("contract_quote", "")).strip()
        if not quote:
            continue
        tokens = re.split(r"\s+", quote)
        pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
        preferred = finding.get("contract_reference", "")
        candidates = [preferred, *(key for key in contract if key != preferred)]
        for reference in candidates:
            match = pattern.search(contract.get(reference, ""))
            if match:
                finding["contract_reference"] = reference
                finding["contract_quote"] = match.group(0)
                break


def markdown(report: dict) -> str:
    lines = ["# Audit ciblé du contrat CDD", ""]
    lines.append(report.get("summary", {}).get("scope_note", ""))
    lines.append("")
    for finding in report.get("findings", []):
        lines.extend(
            [
                f"## {finding.get('id')} — {finding.get('title')}",
                "",
                f"- Catégorie : `{finding.get('category')}`",
                f"- Gravité : `{finding.get('severity')}`",
                f"- Contrat : {finding.get('contract_reference')} — « {finding.get('contract_quote')} »",
                f"- Problème : {finding.get('problem')}",
                f"- Correction : {finding.get('suggested_fix')}",
            ]
        )
        for citation in finding.get("legal_evidence", []):
            lines.append(
                f"- Preuve : `{citation.get('chunk_id')}` ({citation.get('article')}) — "
                f"« {citation.get('quote')} »"
            )
        lines.append("")
    if report.get("not_assessed"):
        lines.extend(["## Non vérifiable avec les trois fichiers", ""])
        lines.extend(f"- {item}" for item in report["not_assessed"])
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    contract = "\n\n---\n\n".join(
        f"CONTRACT_REFERENCE: {item['reference']}\nTEXT:\n{item['text']}"
        for item in payload["contract"]
    )
    law = "\n\n---\n\n".join(evidence_block(item) for item in payload["legal_evidence"])
    user = "\n\n".join(
        [
            "OUTPUT_SCHEMA_EXAMPLE:\n" + json.dumps(OUTPUT_SHAPE, ensure_ascii=False),
            "CONTRACT:\n" + contract,
            "LEGAL_EVIDENCE:\n" + law,
        ]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    input_length = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    print(f"Prompt tokens: {input_length}", flush=True)

    config = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)
    if input_length + 7000 > config.max_position_embeddings:
        factor = max(2.0, (input_length + 7000) / config.max_position_embeddings)
        config.rope_scaling = {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": config.max_position_embeddings,
        }
        config.max_position_embeddings = int(config.max_position_embeddings * factor)
        print(f"Enabled YaRN context: {config.max_position_embeddings}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        config=config,
        device_map="auto",
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=7000,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            repetition_penalty=1.04,
            eos_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    (ROOT / "output").mkdir(parents=True, exist_ok=True)
    (ROOT / "output" / "raw.txt").write_text(answer, encoding="utf-8")
    report = extract_json(answer)
    canonicalize_contract_quotes(report, payload)
    canonicalize_legal_quotes(report, payload)
    validation_errors = validate(report, payload)
    report["validation"] = {
        "passed": not validation_errors,
        "errors": validation_errors,
        "model": MODEL,
        "prompt_tokens": input_length,
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTPUT_MD.write_text(markdown(report), encoding="utf-8")
    print(f"Findings: {len(report.get('findings', []))}", flush=True)
    print(f"Citation validation passed: {not validation_errors}", flush=True)
    if validation_errors:
        print("\n".join(validation_errors), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
