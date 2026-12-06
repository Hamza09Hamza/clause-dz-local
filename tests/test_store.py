import tempfile
import unittest
from pathlib import Path

from legal_rag.store import LegalStore
from legal_rag.types import Chunk, SourceMetadata


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = LegalStore(Path(self.temp_dir.name) / "test.db")

    def tearDown(self) -> None:
        self.store.close()
        self.temp_dir.cleanup()

    def _add(self, source_id: str, title: str, publication_date: str, text: str) -> None:
        metadata = SourceMetadata(title=title, publication_date=publication_date)
        chunk = Chunk(
            id=f"chunk-{source_id}",
            source_id=source_id,
            ordinal=0,
            page_start=1,
            page_end=1,
            article="Article 1",
            text=text,
            embedding=[1.0, 0.0] if source_id == "old" else [0.0, 1.0],
            embedding_model="test",
        )
        self.store.upsert_source(source_id, Path(f"/{source_id}.pdf"), metadata, [chunk])

    def test_publication_date_is_temporal_fallback(self) -> None:
        self._add("old", "Old law", "1990-01-01", "congé annuel travailleur")
        self._add("new", "New law", "2026-01-01", "congé annuel travailleur")
        hits = self.store.search("congé annuel", as_of="2025-12-31", limit=10)
        self.assertEqual([hit.source.title for hit in hits], ["Old law"])

    def test_hybrid_search_uses_vectors(self) -> None:
        self._add("old", "Old law", "1990-01-01", "rémunération mensuelle")
        self._add("new", "New law", "2020-01-01", "disposition sans mot commun")
        hits = self.store.search(
            "salaire",
            as_of="2026-01-01",
            query_embedding=[0.0, 1.0],
            embedding_model="test",
            limit=2,
        )
        self.assertEqual(hits[0].source.title, "New law")


if __name__ == "__main__":
    unittest.main()

