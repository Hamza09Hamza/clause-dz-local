from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .types import Chunk, SearchHit, SourceMetadata


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du",
    "en", "et", "est", "la", "le", "les", "ou", "par", "pour", "sur",
    "un", "une", "the", "of", "to", "and", "في", "من", "على", "إلى",
}


def source_id_for(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:24]


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return -1.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if not norm_left or not norm_right:
        return -1.0
    return dot / (norm_left * norm_right)


class LegalStore:
    def __init__(self, path: str | Path = ".legal-rag/legal.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "LegalStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                title TEXT NOT NULL,
                document_type TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                language TEXT NOT NULL,
                authority TEXT,
                publication_date TEXT,
                effective_from TEXT,
                effective_to TEXT,
                source_url TEXT,
                extra_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                article TEXT,
                text TEXT NOT NULL,
                embedding_json TEXT,
                embedding_model TEXT,
                UNIQUE(source_id, ordinal)
            );
            CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks(source_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                text,
                article,
                source_title,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )

    def upsert_source(
        self,
        source_id: str,
        path: Path | str,
        metadata: SourceMetadata,
        chunks: list[Chunk],
    ) -> None:
        values = asdict(metadata)
        extra = values.pop("extra")
        with self.connection:
            old_ids = [
                row["id"]
                for row in self.connection.execute(
                    "SELECT id FROM chunks WHERE source_id = ?", (source_id,)
                )
            ]
            if old_ids:
                self.connection.executemany(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    [(identifier,) for identifier in old_ids],
                )
            self.connection.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
            self.connection.execute(
                """
                INSERT INTO sources (
                    id, path, title, document_type, jurisdiction, language, authority,
                    publication_date, effective_from, effective_to, source_url, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    path=excluded.path, title=excluded.title,
                    document_type=excluded.document_type,
                    jurisdiction=excluded.jurisdiction, language=excluded.language,
                    authority=excluded.authority, publication_date=excluded.publication_date,
                    effective_from=excluded.effective_from, effective_to=excluded.effective_to,
                    source_url=excluded.source_url, extra_json=excluded.extra_json
                """,
                (
                    source_id,
                    str(path),
                    values["title"],
                    values["document_type"],
                    values["jurisdiction"],
                    values["language"],
                    values["authority"],
                    values["publication_date"],
                    values["effective_from"],
                    values["effective_to"],
                    values["source_url"],
                    json.dumps(extra, ensure_ascii=False),
                ),
            )
            for chunk in chunks:
                self.connection.execute(
                    """
                    INSERT INTO chunks (
                        id, source_id, ordinal, page_start, page_end, article, text,
                        embedding_json, embedding_model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        chunk.source_id,
                        chunk.ordinal,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.article,
                        chunk.text,
                        json.dumps(chunk.embedding) if chunk.embedding is not None else None,
                        chunk.embedding_model,
                    ),
                )
                self.connection.execute(
                    "INSERT INTO chunks_fts (chunk_id, text, article, source_title) VALUES (?, ?, ?, ?)",
                    (chunk.id, chunk.text, chunk.article or "", metadata.title),
                )

    def set_embeddings(
        self,
        items: Iterable[tuple[str, list[float]]],
        model: str,
    ) -> None:
        with self.connection:
            self.connection.executemany(
                "UPDATE chunks SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                [(json.dumps(vector), model, chunk_id) for chunk_id, vector in items],
            )

    def chunks_without_embeddings(self, model: str) -> list[Chunk]:
        rows = self.connection.execute(
            """
            SELECT * FROM chunks
            WHERE embedding_json IS NULL OR embedding_model IS NULL OR embedding_model != ?
            ORDER BY source_id, ordinal
            """,
            (model,),
        ).fetchall()
        return [self._chunk(row) for row in rows]

    def list_sources(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.connection.execute("SELECT * FROM sources ORDER BY title")]

    def get_chunks(self, identifiers: Iterable[str]) -> dict[str, tuple[Chunk, SourceMetadata]]:
        ids = list(dict.fromkeys(identifiers))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.connection.execute(
            f"""
            SELECT c.*, s.title, s.document_type, s.jurisdiction, s.language,
                   s.authority, s.publication_date, s.effective_from, s.effective_to,
                   s.source_url, s.extra_json
            FROM chunks c JOIN sources s ON s.id = c.source_id
            WHERE c.id IN ({placeholders})
            """,
            ids,
        ).fetchall()
        return {row["id"]: (self._chunk(row), self._metadata(row)) for row in rows}

    def search(
        self,
        query: str,
        *,
        as_of: str | None = None,
        jurisdiction: str = "DZ",
        limit: int = 8,
        query_embedding: list[float] | None = None,
        embedding_model: str | None = None,
    ) -> list[SearchHit]:
        eligible_sql = """
            s.jurisdiction = ?
            AND (? IS NULL OR COALESCE(s.effective_from, s.publication_date) IS NULL
                 OR COALESCE(s.effective_from, s.publication_date) <= ?)
            AND (? IS NULL OR s.effective_to IS NULL OR s.effective_to >= ?)
        """
        eligible_args: list[object] = [jurisdiction, as_of, as_of, as_of, as_of]
        tokens = [
            token.lower()
            for token in TOKEN_RE.findall(query)
            if len(token) > 2 and token.lower() not in STOPWORDS
        ][:28]
        lexical_rows: list[sqlite3.Row] = []
        if tokens:
            query_parts = [f'"{token.replace(chr(34), "")}"' for token in tokens]
            for line in query.splitlines():
                phrase_tokens = [token.lower() for token in TOKEN_RE.findall(line)]
                if 2 <= len(phrase_tokens) <= 10:
                    phrase = " ".join(phrase_tokens).replace('"', "")
                    query_parts.append(f'"{phrase}"')
            fts_query = " OR ".join(dict.fromkeys(query_parts))
            lexical_rows = self.connection.execute(
                f"""
                SELECT c.*, s.title, s.document_type, s.jurisdiction, s.language,
                       s.authority, s.publication_date, s.effective_from, s.effective_to,
                       s.source_url, s.extra_json, bm25(chunks_fts) AS lexical_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                JOIN sources s ON s.id = c.source_id
                WHERE chunks_fts MATCH ? AND {eligible_sql}
                ORDER BY lexical_score
                LIMIT ?
                """,
                [fts_query, *eligible_args, max(limit * 5, 30)],
            ).fetchall()

        scores: dict[str, float] = {}
        ranks: dict[str, dict[str, int | None]] = {}
        records: dict[str, sqlite3.Row] = {}
        for rank, row in enumerate(lexical_rows, start=1):
            identifier = row["id"]
            records[identifier] = row
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (60 + rank)
            ranks.setdefault(identifier, {"lexical": None, "vector": None})["lexical"] = rank

        if query_embedding is not None:
            vector_rows = self.connection.execute(
                f"""
                SELECT c.*, s.title, s.document_type, s.jurisdiction, s.language,
                       s.authority, s.publication_date, s.effective_from, s.effective_to,
                       s.source_url, s.extra_json
                FROM chunks c JOIN sources s ON s.id = c.source_id
                WHERE c.embedding_json IS NOT NULL
                  AND (? IS NULL OR c.embedding_model = ?)
                  AND {eligible_sql}
                """,
                [embedding_model, embedding_model, *eligible_args],
            ).fetchall()
            vector_rows = sorted(
                vector_rows,
                key=lambda row: _cosine(query_embedding, json.loads(row["embedding_json"])),
                reverse=True,
            )[: max(limit * 5, 30)]
            for rank, row in enumerate(vector_rows, start=1):
                identifier = row["id"]
                records[identifier] = row
                scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (60 + rank)
                ranks.setdefault(identifier, {"lexical": None, "vector": None})["vector"] = rank

        ordered = sorted(scores, key=scores.get, reverse=True)[:limit]
        return [
            SearchHit(
                chunk=self._chunk(records[identifier]),
                source=self._metadata(records[identifier]),
                score=scores[identifier],
                lexical_rank=ranks[identifier]["lexical"],
                vector_rank=ranks[identifier]["vector"],
            )
            for identifier in ordered
        ]

    @staticmethod
    def _chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"],
            source_id=row["source_id"],
            ordinal=row["ordinal"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            article=row["article"],
            text=row["text"],
            embedding=json.loads(row["embedding_json"]) if row["embedding_json"] else None,
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _metadata(row: sqlite3.Row) -> SourceMetadata:
        return SourceMetadata(
            title=row["title"],
            document_type=row["document_type"],
            jurisdiction=row["jurisdiction"],
            language=row["language"],
            authority=row["authority"],
            publication_date=row["publication_date"],
            effective_from=row["effective_from"],
            effective_to=row["effective_to"],
            source_url=row["source_url"],
            extra=json.loads(row["extra_json"]),
        )
