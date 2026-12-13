from __future__ import annotations

import unittest

from cseval.calibration import calibrate_judge, evaluate_judge_scores
from cseval.models import JudgeCase, PairwiseComparison


def make_case(index: int, score: int, confidence: float = 0.9) -> JudgeCase:
    return JudgeCase(
        case_id=f"case-{index}",
        category="policy",
        question="问题",
        answer="回答",
        reference_answer="参考答案",
        contexts=("上下文",),
        human_score=score,
        judge_score=score,
        judge_confidence=confidence,
    )


class CalibrationTests(unittest.TestCase):
    def test_perfect_judge_has_full_agreement(self) -> None:
        cases = [make_case(index, (index % 5) + 1) for index in range(20)]
        result = evaluate_judge_scores(cases)
        self.assertEqual(result["raw_agreement"], 1.0)
        self.assertEqual(result["quadratic_weighted_kappa"], 1.0)
        self.assertEqual(result["mae"], 0.0)

    def test_calibration_returns_threshold_sweep(self) -> None:
        cases = [make_case(index, (index % 5) + 1, 0.8) for index in range(20)]
        result = calibrate_judge(cases)
        self.assertEqual(len(result["threshold_sweep"]), 5)
        self.assertEqual(len(result["shift_sweep"]), 5)
        self.assertIn("recommended_pass_threshold", result)
        self.assertIn("class_balance", result["baseline"])
        self.assertIn("stability", result)
        self.assertIn("position_bias", result)

    def test_systematic_upward_bias_suggests_negative_shift(self) -> None:
        cases: list[JudgeCase] = []
        expected = [1, 2, 3, 4, 5] * 4
        predicted = [min(5, score + 1) for score in expected]
        for index, (human, judge) in enumerate(zip(expected, predicted)):
            cases.append(
                JudgeCase(
                    case_id=f"bias-{index}",
                    category="policy",
                    question="问题",
                    answer="回答",
                    reference_answer="参考答案",
                    contexts=("上下文",),
                    human_score=human,
                    judge_score=judge,
                    judge_confidence=0.8,
                )
            )
        result = calibrate_judge(cases)
        self.assertLess(result["calibrated"]["shift"], 0)

    def test_position_bias_detects_fixed_position(self) -> None:
        cases = [make_case(index, (index % 5) + 1) for index in range(20)]
        result = calibrate_judge(
            cases,
            position_bias=[
                PairwiseComparison("a", "A", "B"),
                PairwiseComparison("b", "A", "A"),
            ],
        )
        self.assertEqual(result["position_bias"]["both_correct"], 1)
        self.assertEqual(result["position_bias"]["first_position_bias"], 1)
        self.assertEqual(result["position_bias"]["position_bias_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
