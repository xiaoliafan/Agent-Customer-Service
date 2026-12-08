from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .metrics import cohen_kappa, confusion_matrix, macro_f1, mean, weighted_kappa
from .models import JudgeCase
from .statistics import bootstrap_confidence_interval

LABELS = (1, 2, 3, 4, 5)


def _clamp_score(value: float) -> int:
    return max(1, min(5, int(math.floor(value + 0.5))))


def _shift_scores(scores: list[int], shift: float) -> list[int]:
    return [_clamp_score(score + shift) for score in scores]


def _per_class_metrics(actual: list[int], predicted: list[int]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for label in LABELS:
        support = sum(item == label for item in actual)
        predicted_count = sum(item == label for item in predicted)
        true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result.append(
            {
                "label": label,
                "support": support,
                "predicted": predicted_count,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
    return result


def _binary_metrics(actual: list[bool], predicted: list[bool]) -> dict[str, float]:
    true_positive = sum(a and p for a, p in zip(actual, predicted))
    false_positive = sum(not a and p for a, p in zip(actual, predicted))
    false_negative = sum(a and not p for a, p in zip(actual, predicted))
    true_negative = sum(not a and not p for a, p in zip(actual, predicted))
    precision = true_positive / (true_positive + false_positive) if (
        true_positive + false_positive
    ) else 0.0
    recall = true_positive / (true_positive + false_negative) if (
        true_positive + false_negative
    ) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (true_positive + true_negative) / len(actual) if actual else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_negative": float(true_negative),
    }


def _ece_and_reliability(
    cases: list[JudgeCase],
    predicted: list[int],
    pass_threshold: int,
    bins: int = 5,
) -> tuple[float, float, list[dict[str, Any]]]:
    binary_actual = [case.human_score >= pass_threshold for case in cases]
    binary_predicted = [score >= pass_threshold for score in predicted]
    pass_probabilities = [
        case.judge_confidence if is_pass else 1 - case.judge_confidence
        for case, is_pass in zip(cases, binary_predicted)
    ]
    correctness = [actual == expected for actual, expected in zip(binary_actual, binary_predicted)]
    correctness_confidence = [case.judge_confidence for case in cases]
    brier = mean(
        (probability - float(actual)) ** 2
        for probability, actual in zip(pass_probabilities, binary_actual)
    )
    bucket_rows: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            (probability, correct)
            for probability, correct in zip(correctness_confidence, correctness)
            if lower <= probability < upper or (index == bins - 1 and probability == 1.0)
        ]
        if not members:
            bucket_rows.append(
                {
                    "range": f"{lower:.1f}-{upper:.1f}",
                    "count": 0,
                    "mean_confidence": 0.0,
                    "accuracy": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        confidence = mean(item[0] for item in members)
        accuracy = mean(float(item[1]) for item in members)
        gap = abs(confidence - accuracy)
        ece += len(members) / len(cases) * gap
        bucket_rows.append(
            {
                "range": f"{lower:.1f}-{upper:.1f}",
                "count": len(members),
                "mean_confidence": round(confidence, 4),
                "accuracy": round(accuracy, 4),
                "gap": round(gap, 4),
            }
        )
    return round(ece, 4), round(brier, 4), bucket_rows


def evaluate_judge_scores(
    cases: list[JudgeCase],
    pass_threshold: int = 4,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("judge calibration requires at least one case")
    actual = [case.human_score for case in cases]
    predicted = [case.judge_score for case in cases]
    binary_actual = [score >= pass_threshold for score in actual]
    binary_predicted = [score >= pass_threshold for score in predicted]
    ece, brier, reliability = _ece_and_reliability(cases, predicted, pass_threshold)
    signed_errors = [p - a for a, p in zip(actual, predicted)]
    over_scored = sum(error > 0 for error in signed_errors)
    under_scored = sum(error < 0 for error in signed_errors)
    return {
        "cases": len(cases),
        "pass_threshold": pass_threshold,
        "raw_agreement": round(mean(float(a == p) for a, p in zip(actual, predicted)), 4),
        "cohen_kappa": round(cohen_kappa(actual, predicted), 4),
        "linear_weighted_kappa": round(weighted_kappa(actual, predicted, "linear"), 4),
        "quadratic_weighted_kappa": round(weighted_kappa(actual, predicted, "quadratic"), 4),
        "macro_f1": round(macro_f1(actual, predicted), 4),
        "mae": round(mean(abs(error) for error in signed_errors), 4),
        "rmse": round(math.sqrt(mean(error**2 for error in signed_errors)), 4),
        "over_scored_cases": over_scored,
        "under_scored_cases": under_scored,
        "pass_precision_recall_f1": _binary_metrics(binary_actual, binary_predicted),
        "ece": ece,
        "brier_score": brier,
        "reliability_bins": reliability,
        "confusion_matrix": confusion_matrix(actual, predicted, LABELS),
        "per_class": _per_class_metrics(actual, predicted),
    }


def _threshold_sweep(cases: list[JudgeCase]) -> list[dict[str, Any]]:
    actual_scores = [case.human_score for case in cases]
    predicted_scores = [case.judge_score for case in cases]
    actual_pass = [score >= 4 for score in actual_scores]
    rows: list[dict[str, Any]] = []
    for threshold in LABELS:
        predicted_pass = [score >= threshold for score in predicted_scores]
        binary = _binary_metrics(actual_pass, predicted_pass)
        rows.append(
            {
                "threshold": threshold,
                "pass_rate": round(mean(float(item) for item in predicted_pass), 4),
                **binary,
            }
        )
    return rows


def _shift_sweep(cases: list[JudgeCase]) -> list[dict[str, Any]]:
    actual = [case.human_score for case in cases]
    predicted = [case.judge_score for case in cases]
    rows: list[dict[str, Any]] = []
    for shift in (-1.0, -0.5, 0.0, 0.5, 1.0):
        shifted = _shift_scores(predicted, shift)
        rows.append(
            {
                "shift": shift,
                "quadratic_weighted_kappa": round(weighted_kappa(actual, shifted, "quadratic"), 4),
                "cohen_kappa": round(cohen_kappa(actual, shifted), 4),
                "raw_agreement": round(
                    mean(float(a == p) for a, p in zip(actual, shifted)), 4
                ),
                "mae": round(mean(abs(a - p) for a, p in zip(actual, shifted)), 4),
            }
        )
    return rows


def _slice_metrics(cases: list[JudgeCase]) -> dict[str, Any]:
    groups: dict[str, list[JudgeCase]] = defaultdict(list)
    for case in cases:
        groups[case.category].append(case)
    result: dict[str, Any] = {}
    for category, members in sorted(groups.items()):
        actual = [case.human_score for case in members]
        predicted = [case.judge_score for case in members]
        result[category] = {
            "count": len(members),
            "raw_agreement": round(mean(float(a == p) for a, p in zip(actual, predicted)), 4),
            "quadratic_weighted_kappa": round(
                weighted_kappa(actual, predicted, "quadratic"), 4
            ),
            "mae": round(mean(abs(a - p) for a, p in zip(actual, predicted)), 4),
        }
    return result


def _alignment_recommendation(qwk: float, ece: float) -> tuple[str, str]:
    if qwk >= 0.8 and ece <= 0.1:
        return "strong", "Judge 与人工评分高度一致，可以进入小流量在线验证。"
    if qwk >= 0.67 and ece <= 0.15:
        return "acceptable", "Judge 一致性可接受，建议针对低分尾部和边界样本补充规则。"
    if qwk >= 0.4:
        return "moderate", "Judge 仅达到中等一致性，暂不应替代人工抽检。"
    return "weak", "Judge 与人工标准偏差较大，应优先修订评分细则并重新标注。"


def calibrate_judge(
    cases: list[JudgeCase],
    pass_threshold: int = 4,
) -> dict[str, Any]:
    baseline = evaluate_judge_scores(cases, pass_threshold)
    threshold_sweep = _threshold_sweep(cases)
    shift_sweep = _shift_sweep(cases)
    best_shift = max(
        shift_sweep,
        key=lambda row: (
            row["quadratic_weighted_kappa"],
            row["cohen_kappa"],
            -row["mae"],
        ),
    )
    shifted_scores = _shift_scores(
        [case.judge_score for case in cases],
        float(best_shift["shift"]),
    )
    shifted_cases = [
        JudgeCase(
            case_id=case.case_id,
            category=case.category,
            question=case.question,
            answer=case.answer,
            reference_answer=case.reference_answer,
            contexts=case.contexts,
            human_score=case.human_score,
            judge_score=score,
            judge_confidence=case.judge_confidence,
            rationale=case.rationale,
            critical_error=case.critical_error,
            tags=case.tags,
        )
        for case, score in zip(cases, shifted_scores)
    ]
    calibrated = evaluate_judge_scores(shifted_cases, pass_threshold)
    best_threshold = max(
        threshold_sweep,
        key=lambda row: (row["f1"], row["accuracy"], -row["false_positive"]),
    )
    status, recommendation = _alignment_recommendation(
        baseline["quadratic_weighted_kappa"],
        baseline["ece"],
    )
    return {
        "schema_version": "1.0",
        "evaluation": "ecommerce_customer_service_judge_calibration",
        "baseline": baseline,
        "calibrated": {
            "method": "global_score_shift",
            "shift": best_shift["shift"],
            "summary": calibrated,
            "quadratic_weighted_kappa_delta": round(
                calibrated["quadratic_weighted_kappa"]
                - baseline["quadratic_weighted_kappa"],
                4,
            ),
            "mae_delta": round(calibrated["mae"] - baseline["mae"], 4),
        },
        "threshold_sweep": threshold_sweep,
        "shift_sweep": shift_sweep,
        "recommended_pass_threshold": best_threshold["threshold"],
        "calibration_status": status,
        "recommendation": recommendation,
        "slices": _slice_metrics(cases),
        "confidence_intervals": {
            "raw_agreement": bootstrap_confidence_interval(
                cases,
                lambda sample: mean(
                    float(case.human_score == case.judge_score) for case in sample
                ),
            ),
            "quadratic_weighted_kappa": bootstrap_confidence_interval(
                cases,
                lambda sample: weighted_kappa(
                    [case.human_score for case in sample],
                    [case.judge_score for case in sample],
                    "quadratic",
                ),
            ),
        },
    }
