#!/usr/bin/env python3
"""Score OCR engines on the Law 90-11 scan with objective, document-specific checks.

Usage: score_ocr.py engine_a.txt engine_b.txt ...
Each file is the full extracted text of context/90-11.pdf from one engine.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


# Facts a downstream contract audit depends on; each must survive OCR verbatim
# (modulo whitespace). Wording taken from the printed Journal officiel page.
KEY_FACTS = {
    "art12_cdd_duration_and_reason": r"مدة\s+علاقة\s+العمل\s+وأسباب",
    "art14_requalification": r"عقد\s+عمل\s+لمدة\s+غير\s+محدودة",
    "art18_probation_6_months": r"ستة\s*[()]?\s*0?6\s*[()]?\s*اشهر",
    "art18_probation_12_months": r"اثني\s+عشر\s*[()]?\s*12\s*[()]?\s*شهرا",
    "art39_leave_waiver_void": r"باطلا\s+وعديم\s+الاثر",
    "art41_two_and_half_days": r"يومين\s+ونصف\s+يوم",
    "art41_thirty_days_cap": r"ثلاثين\s*[()]?\s*30\s*[()]?\s*يوما\s+تقويميا",
}
ARTICLE_COUNT = 158


def normalize(text: str) -> str:
    text = re.sub(r"[‎‏‪-‮ـ]", "", text)  # bidi marks, tatweel
    text = re.sub(r"[إأآ]", "ا", text)
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return text


def score(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    text = normalize(raw)
    facts = {name: bool(re.search(normalize(pattern), text)) for name, pattern in KEY_FACTS.items()}
    articles = {
        int(number)
        for number in re.findall(r"الماد[ةه]\s*(\d{1,3})", text)
        if 1 <= int(number) <= ARTICLE_COUNT
    }
    tokens = re.findall(r"\w+", raw)
    latin = [token for token in tokens if re.fullmatch(r"[A-Za-z]{2,}", token)]
    return {
        "engine": path.stem,
        "chars": len(raw),
        "articles_found": len(articles),
        "articles_missing": sorted(set(range(1, ARTICLE_COUNT + 1)) - articles),
        "facts_ok": sum(facts.values()),
        "facts": facts,
        "latin_junk_ratio": round(len(latin) / max(1, len(tokens)), 4),
    }


def main() -> None:
    results = [score(Path(arg)) for arg in sys.argv[1:]]
    for result in results:
        print(
            f"{result['engine']:<24} articles {result['articles_found']:>3}/{ARTICLE_COUNT}  "
            f"facts {result['facts_ok']}/{len(KEY_FACTS)}  "
            f"latin-junk {result['latin_junk_ratio']:.2%}  chars {result['chars']}"
        )
        failed = [name for name, ok in result["facts"].items() if not ok]
        if failed:
            print(f"{'':<24} missing facts: {', '.join(failed)}")
        if result["articles_missing"]:
            print(f"{'':<24} missing articles: {result['articles_missing']}")


if __name__ == "__main__":
    main()
