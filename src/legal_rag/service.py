from __future__ import annotations

from pathlib import Path

from .chunking import chunk_pages
from .extract import extract_text
from .local_models import LocalModelClient
from .store import LegalStore, source_id_for
from .types import SourceMetadata


def ingest_document(
    store: LegalStore,
    path: str | Path,
    metadata: SourceMetadata,
    *,
    models: LocalModelClient | None = None,
    embed: bool = True,
    ocr_languages: str = "fra+ara+eng",
    stored_path: str | None = None,
) -> tuple[str, int]:
    """stored_path: what the index records as the source's path (e.g. the manifest's relative path);
    defaults to the absolute path of the file."""
    file_path = Path(path).expanduser().resolve()
    source_id = source_id_for(file_path)
    pages = extract_text(file_path, ocr_languages=ocr_languages)
    chunks = chunk_pages(source_id, pages)
    if embed:
        if models is None:
            raise ValueError("A local model client is required when embed=True")
        vectors = models.embed([chunk.text for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            chunk.embedding = vector
            chunk.embedding_model = models.embedding_model
    store.upsert_source(source_id, stored_path or file_path, metadata, chunks)
    return source_id, len(chunks)


def embed_pending(store: LegalStore, models: LocalModelClient) -> int:
    chunks = store.chunks_without_embeddings(models.embedding_model)
    if not chunks:
        return 0
    vectors = models.embed([chunk.text for chunk in chunks])
    store.set_embeddings(
        [(chunk.id, vector) for chunk, vector in zip(chunks, vectors)],
        models.embedding_model,
    )
    return len(chunks)

