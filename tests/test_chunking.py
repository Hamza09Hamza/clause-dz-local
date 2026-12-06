import unittest

from legal_rag.chunking import chunk_pages, split_contract_clauses
from legal_rag.types import PageText


class ChunkingTests(unittest.TestCase):
    def test_article_continues_across_pages(self) -> None:
        pages = [
            PageText(1, "Préambule\nArticle 1 : Recrutement\nPremière phrase."),
            PageText(2, "Suite de la première phrase.\nArt. 2. — Durée\nDeuxième texte."),
        ]
        chunks = chunk_pages("source", pages, max_chars=1000)
        articles = {chunk.article: chunk for chunk in chunks if chunk.article}
        self.assertIn("Article 1", articles)
        self.assertIn("Suite de la première phrase", articles["Article 1"].text)
        self.assertEqual(articles["Article 1"].page_end, 2)
        self.assertIn("Art. 2", articles)

    def test_contract_clause_labels_are_preserved(self) -> None:
        clauses = split_contract_clauses(
            [PageText(1, "Article 01 : Objet\nTexte A\nArticle 02 : Durée\nTexte B")]
        )
        self.assertEqual([item["reference"] for item in clauses], ["Article 01", "Article 02"])


if __name__ == "__main__":
    unittest.main()

