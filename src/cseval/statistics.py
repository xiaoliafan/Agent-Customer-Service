from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def bootstrap_confidence_interval(
    samples: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap interval with a deterministic seed for reproducible reports."""

    if not samples:
        return {"lower": 0.0, "upper": 0.0, "estimate": 0.0}
    randomizer = random.Random(seed)
    estimates: list[float] = []
    size = len(samples)
    for _ in range(n_resamples):
        resampled = [samples[randomizer.randrange(size)] for _ in range(size)]
        estimates.append(float(statistic(resampled)))
    estimates.sort()
    alpha = (1 - confidence) / 2
    lower_index = max(0, int(alpha * n_resamples) - 1)
    upper_index = min(n_resamples - 1, int((1 - alpha) * n_resamples))
    return {
        "lower": round(estimates[lower_index], 4),
        "upper": round(estimates[upper_index], 4),
        "estimate": round(float(statistic(samples)), 4),
        "confidence": confidence,
        "resamples": n_resamples,
    }

