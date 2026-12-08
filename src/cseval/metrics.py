from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return sum(materialized) / len(materialized) if materialized else 0.0


def retrieval_metrics(
    relevant_doc_ids: Sequence[str],
    retrieved_doc_ids: Sequence[str],
    k: int = 5,
) -> dict[str, float]:
    relevant = set(relevant_doc_ids)
    ranked = list(dict.fromkeys(retrieved_doc_ids))[:k]
    if not relevant:
        return {
            "hit_at_k": 0.0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
        }

    hits = [doc_id in relevant for doc_id in ranked]
    hit_count = sum(hits)
    reciprocal_rank = next(
        (1 / (index + 1) for index, is_hit in enumerate(hits) if is_hit),
        0.0,
    )
    dcg = sum(
        1 / math.log2(index + 2) for index, is_hit in enumerate(hits) if is_hit
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / math.log2(index + 2) for index in range(ideal_hits))
    return {
        "hit_at_k": float(hit_count > 0),
        "recall_at_k": hit_count / len(relevant),
        "precision_at_k": hit_count / len(ranked) if ranked else 0.0,
        "mrr": reciprocal_rank,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
    }


def cohen_kappa(actual: Sequence[int], predicted: Sequence[int]) -> float:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    if not actual:
        return 0.0
    labels = sorted(set(actual) | set(predicted))
    observed = sum(a == p for a, p in zip(actual, predicted)) / len(actual)
    expected = sum(
        (actual.count(label) / len(actual)) * (predicted.count(label) / len(predicted))
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def weighted_kappa(
    actual: Sequence[int],
    predicted: Sequence[int],
    weighting: str = "quadratic",
) -> float:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    if not actual:
        return 0.0
    labels = sorted(set(actual) | set(predicted))
    minimum, maximum = min(labels), max(labels)
    if maximum == minimum:
        return 1.0

    def weight(left: int, right: int) -> float:
        distance = abs(left - right) / (maximum - minimum)
        return distance**2 if weighting == "quadratic" else distance

    observed = sum(weight(a, p) for a, p in zip(actual, predicted)) / len(actual)
    expected = sum(
        (actual.count(a) / len(actual))
        * (predicted.count(p) / len(predicted))
        * weight(a, p)
        for a in labels
        for p in labels
    )
    if expected == 0:
        return 1.0 if observed == 0 else 0.0
    return 1 - observed / expected


def macro_f1(actual: Sequence[int], predicted: Sequence[int]) -> float:
    labels = sorted(set(actual) | set(predicted))
    if not labels:
        return 0.0
    scores: list[float] = []
    for label in labels:
        true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
        false_positive = sum(a != label and p == label for a, p in zip(actual, predicted))
        false_negative = sum(a == label and p != label for a, p in zip(actual, predicted))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def confusion_matrix(
    actual: Sequence[int],
    predicted: Sequence[int],
    labels: Sequence[int] = (1, 2, 3, 4, 5),
) -> list[list[int]]:
    label_to_index = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for expected, observed in zip(actual, predicted):
        if expected in label_to_index and observed in label_to_index:
            matrix[label_to_index[expected]][label_to_index[observed]] += 1
    return matrix

