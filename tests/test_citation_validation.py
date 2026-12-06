import tempfile
import unittest
from pathlib import Path

from legal_rag.audit import ContractAuditor
from legal_rag.store import LegalStore
from legal_rag.types import Chunk, SourceMetadata


class CitationValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = LegalStore(Path(self.temp_dir.name) / "test.db")
        chunk = Chunk(
            id="valid-chunk",
            source_id="law",
            ordinal=0,
            page_start=4,
            page_end=4,
            article="Article 12",
            text="Le contrat à durée déterminée doit indiquer sa durée.",
        )
        self.store.upsert_source(
            "law", Path("/law.pdf"), SourceMetadata(title="Test law"), [chunk]
        )
        self.auditor = ContractAuditor(self.store, models=None)  # type: ignore[arg-type]

    def tearDown(self) -> None:
        self.store.close()
        self.temp_dir.cleanup()

    def test_valid_quote_gets_canonical_source_metadata(self) -> None:
        finding = {
            "status": "non_compliant",
            "severity": "high",
            "analysis": "Missing duration",
            "evidence": [
                {
                    "chunk_id": "valid-chunk",
                    "quote": "doit indiquer sa durée",
                    "source_title": "Invented title",
                }
            ],
        }
        result = self.auditor._validate_findings([finding], {"valid-chunk"})[0]
        self.assertEqual(result["evidence"][0]["source_title"], "Test law")
        self.assertEqual(result["evidence"][0]["article"], "Article 12")

    def test_invented_quote_downgrades_conclusion(self) -> None:
        finding = {
            "status": "non_compliant",
            "severity": "high",
            "analysis": "Claim",
            "evidence": [{"chunk_id": "valid-chunk", "quote": "invented quotation"}],
        }
        result = self.auditor._validate_findings([finding], {"valid-chunk"})[0]
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["severity"], "unknown")
        self.assertEqual(result["evidence"], [])


if __name__ == "__main__":
    unittest.main()

