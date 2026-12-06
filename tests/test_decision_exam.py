import unittest

from eval.decision_exam import _primary_probability


class DecisionExamTests(unittest.TestCase):
    def test_primary_probability_supports_generic_sum_expression(self):
        probabilities = {
            "decision": {
                "direct": 0.31,
                "indirect": 0.27,
                "not_violation": 0.42,
            }
        }

        result = _primary_probability(
            probabilities,
            "sum(decision.direct,decision.indirect)",
        )

        self.assertAlmostEqual(result, 0.58)


if __name__ == "__main__":
    unittest.main()
