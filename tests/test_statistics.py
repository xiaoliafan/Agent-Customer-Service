from __future__ import annotations

import unittest

from cseval.statistics import (
    bootstrap_confidence_interval,
    mcnemar_exact,
    wilson_confidence_interval,
)


class StatisticsTests(unittest.TestCase):
    def test_bootstrap_is_deterministic(self) -> None:
        values = [0.0, 0.5, 0.75, 1.0] * 10
        first = bootstrap_confidence_interval(values, lambda sample: sum(sample) / len(sample))
        second = bootstrap_confidence_interval(values, lambda sample: sum(sample) / len(sample))
        self.assertEqual(first, second)
        self.assertLessEqual(first["lower"], first["estimate"])
        self.assertGreaterEqual(first["upper"], first["estimate"])

    def test_wilson_interval_stays_inside_probability_bounds(self) -> None:
        interval = wilson_confidence_interval(25, 26)
        self.assertGreaterEqual(interval["lower"], 0.0)
        self.assertLessEqual(interval["upper"], 1.0)
        self.assertEqual(interval["method"], "wilson")

    def test_mcnemar_is_symmetric(self) -> None:
        self.assertAlmostEqual(mcnemar_exact(3, 0), mcnemar_exact(0, 3))
        self.assertEqual(mcnemar_exact(0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
