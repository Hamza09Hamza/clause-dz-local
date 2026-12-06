import unittest

from legal_rag.clef_audit import deterministic_drafting_findings


def titles(clauses: dict[str, str]) -> set[str]:
    found = deterministic_drafting_findings([{"reference": ref, "text": text} for ref, text in clauses.items()])
    return {finding["title"] for finding in found}


class DraftingRuleTests(unittest.TestCase):
    def test_unfinished_sentence_is_flagged_whatever_the_word(self) -> None:
        clauses = {"Article 01": "Article 01 : Poste\nLe Salarié peut être affecté dans tout site rattaché à xyz\nIl rend compte."}
        self.assertIn("Phrase inachevée ou champ non rempli", titles(clauses))

    def test_complete_sentences_are_not_flagged(self) -> None:
        clauses = {"Article 01": "Article 01 : Poste\nLe Salarié est affecté au siège de la société.\nIl rend compte."}
        self.assertNotIn("Phrase inachevée ou champ non rempli", titles(clauses))

    def test_empty_employer_and_address(self) -> None:
        empty = {"Section 1": "Entre :\nD'une part,\nEt :\nM : X\nDemeurant : ........\nD'autre part"}
        filled = {"Section 1": "Entre :\nSARL Exemple, Alger\nD’une part,\nEt :\nM : X\nDemeurant : 3 rue des Lilas, Alger\nD'autre part"}
        self.assertTrue({"Employeur non identifié", "Adresse du salarié laissée vide"} <= titles(empty))
        self.assertFalse({"Employeur non identifié", "Adresse du salarié laissée vide"} & titles(filled))

    def test_start_before_signature_only(self) -> None:
        backdated = {"Article 01": "Article 01\nÀ partir du 04/10/2025.", "Article 09": "Article 09\nFait le 16/10/2026."}
        normal = {"Article 01": "Article 01\nÀ partir du 01/03/2026.", "Article 09": "Article 09\nFait le 20/02/2026."}
        self.assertIn("Dates d’effet incompatibles", titles(backdated))
        self.assertNotIn("Dates d’effet incompatibles", titles(normal))


if __name__ == "__main__":
    unittest.main()
