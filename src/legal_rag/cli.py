from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .audit import ContractAuditor
from .local_models import LocalModelClient, LocalModelError
from .service import embed_pending, ingest_document
from .store import LegalStore
from .types import SourceMetadata


def _date(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected an ISO date: YYYY-MM-DD") from exc


def _models(args: argparse.Namespace) -> LocalModelClient:
    return LocalModelClient(
        chat_url=args.chat_url,
        embedding_url=args.embedding_url,
        chat_model=args.chat_model,
        embedding_model=args.embedding_model,
    )


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chat-url", default="http://127.0.0.1:8080")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8081")
    parser.add_argument("--chat-model", default="Qwen3-8B-Q4_K_M")
    parser.add_argument("--embedding-model", default="Qwen3-Embedding-0.6B-Q8_0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="legal-rag",
        description="Local-first legal corpus retrieval and contract auditing",
    )
    parser.add_argument("--db", default=".legal-rag/legal.db")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="OCR, chunk, and index a legal source")
    ingest.add_argument("path")
    ingest.add_argument("--title")
    ingest.add_argument("--type", default="law", dest="document_type")
    ingest.add_argument("--jurisdiction", default="DZ")
    ingest.add_argument("--language", default="fr")
    ingest.add_argument("--authority")
    ingest.add_argument("--publication-date", type=_date)
    ingest.add_argument("--effective-from", type=_date)
    ingest.add_argument("--effective-to", type=_date)
    ingest.add_argument("--source-url")
    ingest.add_argument("--ocr-languages", default="fra+ara+eng")
    ingest.add_argument("--no-embeddings", action="store_true")
    _add_model_arguments(ingest)

    bootstrap = subparsers.add_parser(
        "bootstrap", help="Ingest every source in a corpus manifest"
    )
    bootstrap.add_argument("manifest", nargs="?", default="corpus.json")
    bootstrap.add_argument("--no-embeddings", action="store_true")
    bootstrap.add_argument("--ocr-languages", default="fra+ara+eng")
    _add_model_arguments(bootstrap)

    embed = subparsers.add_parser("embed", help="Embed chunks not yet vectorized")
    _add_model_arguments(embed)

    retrieve = subparsers.add_parser("retrieve", help="Test hybrid retrieval")
    retrieve.add_argument("query")
    retrieve.add_argument("--as-of", type=_date)
    retrieve.add_argument("--jurisdiction", default="DZ")
    retrieve.add_argument("--limit", type=int, default=8)
    retrieve.add_argument("--lexical-only", action="store_true")
    _add_model_arguments(retrieve)

    audit = subparsers.add_parser("audit", help="Audit a contract against the local corpus")
    audit.add_argument("contract")
    audit.add_argument("--as-of", type=_date, required=True)
    audit.add_argument("--jurisdiction", default="DZ")
    audit.add_argument("--output", default="output/audit.json")
    audit.add_argument("--top-k", type=int, default=5)
    _add_model_arguments(audit)

    subparsers.add_parser("sources", help="List indexed sources")
    health = subparsers.add_parser("health", help="Check both local model servers")
    _add_model_arguments(health)
    return parser


def _metadata_from_dict(item: dict[str, object], fallback_title: str) -> SourceMetadata:
    known = {
        "title", "document_type", "jurisdiction", "language", "authority",
        "publication_date", "effective_from", "effective_to", "source_url",
    }
    return SourceMetadata(
        title=str(item.get("title") or fallback_title),
        document_type=str(item.get("document_type") or "law"),
        jurisdiction=str(item.get("jurisdiction") or "DZ"),
        language=str(item.get("language") or "fr"),
        authority=str(item["authority"]) if item.get("authority") else None,
        publication_date=str(item["publication_date"]) if item.get("publication_date") else None,
        effective_from=str(item["effective_from"]) if item.get("effective_from") else None,
        effective_to=str(item["effective_to"]) if item.get("effective_to") else None,
        source_url=str(item["source_url"]) if item.get("source_url") else None,
        extra={key: value for key, value in item.items() if key not in known | {"path", "ocr_languages"}},
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with LegalStore(args.db) as store:
            if args.command == "ingest":
                path = Path(args.path)
                metadata = SourceMetadata(
                    title=args.title or path.stem,
                    document_type=args.document_type,
                    jurisdiction=args.jurisdiction,
                    language=args.language,
                    authority=args.authority,
                    publication_date=args.publication_date,
                    effective_from=args.effective_from,
                    effective_to=args.effective_to,
                    source_url=args.source_url,
                )
                identifier, count = ingest_document(
                    store,
                    path,
                    metadata,
                    models=None if args.no_embeddings else _models(args),
                    embed=not args.no_embeddings,
                    ocr_languages=args.ocr_languages,
                )
                print(json.dumps({"source_id": identifier, "chunks": count}, indent=2))
            elif args.command == "bootstrap":
                manifest_path = Path(args.manifest).resolve()
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                models = None if args.no_embeddings else _models(args)
                results = []
                for item in manifest["sources"]:
                    path = (manifest_path.parent / item["path"]).resolve()
                    metadata = _metadata_from_dict(item, path.stem)
                    identifier, count = ingest_document(
                        store,
                        path,
                        metadata,
                        models=models,
                        embed=not args.no_embeddings,
                        ocr_languages=str(item.get("ocr_languages") or args.ocr_languages),
                        stored_path=item["path"],   # keep the manifest's (relative) path: no machine paths in the index
                    )
                    results.append({"path": str(path), "source_id": identifier, "chunks": count})
                    print(f"Indexed {path.name}: {count} chunks", file=sys.stderr)
                print(json.dumps({"sources": results}, ensure_ascii=False, indent=2))
            elif args.command == "embed":
                count = embed_pending(store, _models(args))
                print(json.dumps({"embedded_chunks": count}, indent=2))
            elif args.command == "retrieve":
                models = _models(args)
                vector = None
                model_name = None
                if not args.lexical_only:
                    instructed = (
                        "Instruct: Retrieve authoritative Algerian legal provisions applicable "
                        "to an employment contract compliance review.\nQuery: " + args.query
                    )
                    vector = models.embed([instructed])[0]
                    model_name = models.embedding_model
                hits = store.search(
                    args.query,
                    as_of=args.as_of,
                    jurisdiction=args.jurisdiction,
                    limit=args.limit,
                    query_embedding=vector,
                    embedding_model=model_name,
                )
                print(json.dumps([hit.to_dict() for hit in hits], ensure_ascii=False, indent=2))
            elif args.command == "audit":
                auditor = ContractAuditor(
                    store,
                    _models(args),
                    jurisdiction=args.jurisdiction,
                    top_k=args.top_k,
                )
                report = auditor.audit(args.contract, as_of=args.as_of)
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({"output": str(output), "findings": report["finding_count"]}, indent=2))
            elif args.command == "sources":
                print(json.dumps(store.list_sources(), ensure_ascii=False, indent=2))
            elif args.command == "health":
                models = _models(args)
                models.wait_until_ready(models.chat_url, timeout_seconds=5)
                models.wait_until_ready(models.embedding_url, timeout_seconds=5)
                print(json.dumps({"chat": "ok", "embedding": "ok"}, indent=2))
    except (ValueError, OSError, LocalModelError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
