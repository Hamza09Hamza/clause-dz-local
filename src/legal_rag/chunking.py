from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .types import Chunk, PageText


ARTICLE_RE = re.compile(
    r"(?im)^[ \t]*(?P<label>(?:article|art\.?|المادة)\s+(?:1\s*er|\d+[\w./-]*))\s*[:.\-—]*"
)


@dataclass(slots=True)
class _Section:
    article: str | None
    page_start: int
    page_end: int
    text: str


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sections_from_pages(pages: list[PageText]) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None
    for page in pages:
        text = normalize_text(page.text)
        matches = list(ARTICLE_RE.finditer(text))
        if not matches:
            if current is None:
                sections.append(_Section(None, page.page, page.page, text))
            elif text:
                current.text = f"{current.text}\n{text}".strip()
                current.page_end = page.page
            continue

        leading = text[: matches[0].start()].strip()
        if leading:
            if current is None:
                sections.append(_Section(None, page.page, page.page, leading))
            else:
                current.text = f"{current.text}\n{leading}".strip()
                current.page_end = page.page

        for index, match in enumerate(matches):
            if current is not None:
                sections.append(current)
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            current = _Section(
                article=normalize_text(match.group("label")).rstrip(".:-— "),
                page_start=page.page,
                page_end=page.page,
                text=text[match.start() : end].strip(),
            )
    if current is not None:
        sections.append(current)
    return [section for section in sections if section.text]


def _window(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return parts


def chunk_pages(
    source_id: str,
    pages: list[PageText],
    *,
    max_chars: int = 3200,
    overlap_chars: int = 250,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for section in _sections_from_pages(pages):
        for piece in _window(section.text, max_chars, overlap_chars):
            digest = hashlib.sha256(
                f"{source_id}|{ordinal}|{section.article}|{piece}".encode("utf-8")
            ).hexdigest()[:24]
            chunks.append(
                Chunk(
                    id=digest,
                    source_id=source_id,
                    ordinal=ordinal,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    article=section.article,
                    text=piece,
                )
            )
            ordinal += 1
    return chunks


def split_contract_clauses(pages: list[PageText]) -> list[dict[str, object]]:
    clauses: list[dict[str, object]] = []
    for number, section in enumerate(_sections_from_pages(pages), start=1):
        clauses.append(
            {
                "id": f"contract-clause-{number}",
                "reference": section.article or f"Section {number}",
                "page_start": section.page_start,
                "page_end": section.page_end,
                "text": section.text,
            }
        )
    return clauses
