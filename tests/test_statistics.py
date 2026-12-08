from __future__ import annotations

import unittest

from cseval.statistics import bootstrap_confidence_interval


class StatisticsTests(unittest.TestCase):
    def test_bootstrap_is_deterministic(self) -> None:
        values = [0.0, 0.5, 0.75, 1.0] * 10
        first = bootstrap_confidence_interval(values, lambda sample: sum(sample) / len(sample))
        second = bootstrap_confidence_interval(values, lambda sample: sum(sample) / len(sample))
        self.assertEqual(first, second)
        self.assertLessEqual(first["lower"], first["estimate"])
        self.assertGreaterEqual(first["upper"], first["estimate"])


if __name__ == "__main__":
    unittest.main()

