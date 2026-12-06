from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PageText:
    page: int
    text: str
    method: str = "native"


@dataclass(slots=True)
class SourceMetadata:
    title: str
    document_type: str = "law"
    jurisdiction: str = "DZ"
    language: str = "fr"
    authority: str | None = None
    publication_date: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    source_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    id: str
    source_id: str
    ordinal: int
    page_start: int
    page_end: int
    article: str | None
    text: str
    embedding: list[float] | None = None
    embedding_model: str | None = None


@dataclass(slots=True)
class SearchHit:
    chunk: Chunk
    source: SourceMetadata
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        chunk = asdict(self.chunk)
        if not include_embedding:
            chunk.pop("embedding", None)
        return {
            "chunk": chunk,
            "source": asdict(self.source),
            "score": self.score,
            "lexical_rank": self.lexical_rank,
            "vector_rank": self.vector_rank,
        }

