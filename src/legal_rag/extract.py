from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from .types import PageText


class ExtractionError(RuntimeError):
    pass


def _run(command: list[str], *, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ExtractionError(f"Required command is not installed: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        raise ExtractionError(f"Command failed ({command[0]}): {message}") from exc


def _installed_tesseract_languages() -> set[str]:
    if not shutil.which("tesseract"):
        return set()
    output = _run(["tesseract", "--list-langs"]).stdout.splitlines()[1:]
    return {line.strip() for line in output if line.strip()}


def _choose_ocr_languages(requested: str) -> str:
    installed = _installed_tesseract_languages()
    selected = [lang for lang in requested.split("+") if lang in installed]
    if selected:
        return "+".join(selected)
    if "eng" in installed:
        return "eng"
    raise ExtractionError(
        "Tesseract is installed without a requested OCR language. "
        f"Requested={requested!r}; installed={sorted(installed)}"
    )


OCR_DPI = 300
# Per-column OCR recovers text Tesseract truncates at column ends (e.g. Art. 41 of
# Law 90-11) but drops other lines (Arts. 12, 14), so it stays opt-in until a
# layout-aware OCR model replaces Tesseract.
OCR_COLUMN_SPLIT = False


def _read_pgm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    fields: list[bytes] = []
    position = 0
    while len(fields) < 4:
        while data[position : position + 1].isspace():
            position += 1
        if data[position : position + 1] == b"#":
            position = data.index(b"\n", position) + 1
            continue
        end = position
        while not data[end : end + 1].isspace():
            end += 1
        fields.append(data[position:end])
        position = end
    if fields[0] != b"P5" or int(fields[3]) > 255:
        raise ExtractionError(f"Unsupported page image format in {path}")
    width, height = int(fields[1]), int(fields[2])
    return width, height, data[position + 1 : position + 1 + width * height]


def _find_header_rule(width: int, height: int, pixels: bytes) -> int:
    """Return the first row below the running-header rule, or 0 when there is none."""
    for y in range(int(height * 0.12)):
        row = pixels[y * width : (y + 1) * width]
        if sum(1 for value in row[::2] if value < 128) > width * 0.6 / 2:
            end = y
            while end < height and sum(1 for value in pixels[end * width : (end + 1) * width : 2] if value < 128) > width * 0.3 / 2:
                end += 1
            return end + 2
    return 0


def _find_column_gutter(width: int, height: int, pixels: bytes) -> tuple[int, int] | None:
    """Return (gutter_x, body_top) when the page body has a clean central gutter."""
    body_top = _find_header_rule(width, height, pixels)
    rows = range(body_top, height, 3)
    best_x, best_dark = -1, None
    for x in range(int(width * 0.35), int(width * 0.65)):
        dark = sum(1 for y in rows if pixels[y * width + x] < 128)
        if best_dark is None or dark < best_dark:
            best_x, best_dark = x, dark
    if best_dark is None or best_dark > len(rows) * 0.01:
        return None
    return best_x, body_top


def _tesseract(image: Path, languages: str, psm: str) -> str:
    return _run(["tesseract", str(image), "stdout", "-l", languages, "--psm", psm]).stdout.strip()


def _arabic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if "؀" <= char <= "ۿ") / len(letters)


def _ocr_pdf_page(path: Path, page: int, languages: str) -> str:
    with tempfile.TemporaryDirectory(prefix="legal-rag-ocr-") as temp_dir:
        prefix = Path(temp_dir) / "page"
        _run(
            [
                "pdftoppm",
                "-f",
                str(page),
                "-l",
                str(page),
                "-r",
                str(OCR_DPI),
                "-gray",
                "-singlefile",
                str(path),
                str(prefix),
            ]
        )
        image = prefix.with_suffix(".pgm")
        width, height, pixels = _read_pgm(image)
        gutter = _find_column_gutter(width, height, pixels) if OCR_COLUMN_SPLIT else None
        if gutter is None:
            return _tesseract(image, languages, "3")

        # Tesseract's automatic layout analysis merges or truncates the narrow
        # newspaper columns of the Journal Officiel, so OCR each column alone.
        gutter_x, body_top = gutter
        crops = {"left": (0, gutter_x), "right": (gutter_x, width)}
        texts: dict[str, str] = {}
        for name, (x0, x1) in crops.items():
            column = Path(temp_dir) / f"{name}.pgm"
            column_width = x1 - x0
            rows = (
                pixels[y * width + x0 : y * width + x1] for y in range(body_top, height)
            )
            column.write_bytes(
                f"P5\n{column_width} {height - body_top}\n255\n".encode() + b"".join(rows)
            )
            texts[name] = _tesseract(column, languages, "4")
        order = ("right", "left") if _arabic_ratio(texts["left"] + texts["right"]) > 0.5 else ("left", "right")
        parts = [texts[name] for name in order]
        if body_top > 20:
            header = Path(temp_dir) / "header.pgm"
            header.write_bytes(f"P5\n{width} {body_top}\n255\n".encode() + pixels[: width * body_top])
            parts.insert(0, _tesseract(header, languages, "6"))
        return "\n\n".join(parts).strip()


VISION_SOURCE = Path(__file__).with_name("vision_ocr.swift")
VISION_BINARY = Path.home() / ".cache" / "legal-rag" / "vision-ocr"
# Apple Vision reads "(06)" as "^-06)", "!%12)" or "!44%)".
_VISION_BROKEN_PAREN = re.compile(r"(?<![(\d])[%!^\-]{1,3}(\d{1,3})%?\)")


def _vision_ocr_binary() -> Path | None:
    """Return the on-device Apple Vision OCR tool, compiling it on first use.

    Measured on the Law 90-11 scan: 156/158 article headings and 0.25% stray
    Latin tokens, against 132/158 and 2.5% for Tesseract.
    """
    if platform.system() != "Darwin" or os.environ.get("LEGAL_RAG_OCR") == "tesseract":
        return None
    if VISION_BINARY.exists() and VISION_BINARY.stat().st_mtime >= VISION_SOURCE.stat().st_mtime:
        return VISION_BINARY
    if not shutil.which("swiftc"):
        return None
    VISION_BINARY.parent.mkdir(parents=True, exist_ok=True)
    _run(["swiftc", "-O", str(VISION_SOURCE), "-o", str(VISION_BINARY)])
    return VISION_BINARY


def _vision_ocr_page(binary: Path, path: Path, page: int) -> str:
    with tempfile.TemporaryDirectory(prefix="legal-rag-vision-") as temp_dir:
        prefix = Path(temp_dir) / "page"
        _run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(OCR_DPI),
              "-png", "-singlefile", str(path), str(prefix)])
        output = _run([str(binary), str(prefix.with_suffix(".png"))]).stdout
    lines = [line for line in output.splitlines() if not line.startswith("=== ")]
    return _VISION_BROKEN_PAREN.sub(r"(\1)", "\n".join(lines)).strip()


def extract_pdf(
    path: Path,
    *,
    ocr_languages: str = "fra+ara+eng",
    min_native_characters: int = 80,
) -> list[PageText]:
    """Extract each PDF page, applying OCR only where native text is inadequate."""
    if not shutil.which("pdftotext"):
        raise ExtractionError("pdftotext is required to extract PDFs")
    result = _run(["pdftotext", "-raw", str(path), "-"])
    raw_pages = result.stdout.split("\f")
    if raw_pages and not raw_pages[-1].strip():
        raw_pages.pop()
    pages: list[PageText] = []
    ocr_language_set: str | None = None
    for page_number, raw_text in enumerate(raw_pages, start=1):
        clean = raw_text.strip()
        alphanumeric = sum(character.isalnum() for character in clean)
        if alphanumeric >= min_native_characters:
            pages.append(PageText(page=page_number, text=clean, method="native"))
            continue
        vision = _vision_ocr_binary()
        if vision is not None:
            pages.append(
                PageText(
                    page=page_number,
                    text=_vision_ocr_page(vision, path, page_number),
                    method="ocr:apple-vision",
                )
            )
            continue
        if ocr_language_set is None:
            ocr_language_set = _choose_ocr_languages(ocr_languages)
        pages.append(
            PageText(
                page=page_number,
                text=_ocr_pdf_page(path, page_number, ocr_language_set),
                method=f"ocr:{ocr_language_set}",
            )
        )
    if not pages:
        raise ExtractionError(f"No pages could be extracted from {path}")
    return pages


def extract_docx(path: Path) -> list[PageText]:
    """Read Word paragraphs in document order without external Python packages."""
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ExtractionError(f"Invalid DOCX file: {path}") from exc

    root = ET.fromstring(xml)
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs: list[str] = []
    for paragraph in root.iter(f"{namespace}p"):
        pieces: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{namespace}t" and node.text:
                pieces.append(node.text)
            elif node.tag == f"{namespace}tab":
                pieces.append("\t")
            elif node.tag in {f"{namespace}br", f"{namespace}cr"}:
                pieces.append("\n")
        text = "".join(pieces).strip()
        if text:
            paragraphs.append(text)
    return [PageText(page=1, text="\n\n".join(paragraphs), method="docx-xml")]


def extract_text(path: str | Path, *, ocr_languages: str = "fra+ara+eng") -> list[PageText]:
    file_path = Path(path).expanduser().resolve()
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(file_path, ocr_languages=ocr_languages)
    if suffix == ".docx":
        return extract_docx(file_path)
    if suffix in {".txt", ".md"}:
        return [PageText(page=1, text=file_path.read_text(encoding="utf-8"), method="text")]
    raise ExtractionError(f"Unsupported document type: {suffix or '(none)'}")
