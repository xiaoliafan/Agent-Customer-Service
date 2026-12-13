from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from statistics import NormalDist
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
        "method": "percentile_bootstrap",
    }


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> dict[str, float | str | int]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return {
            "lower": 0.0,
            "upper": 0.0,
            "estimate": 0.0,
            "confidence": confidence,
            "n": 0,
            "method": "wilson",
        }
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return {
        "lower": round(max(0.0, center - half_width), 4),
        "upper": round(min(1.0, center + half_width), 4),
        "estimate": round(proportion, 4),
        "confidence": confidence,
        "n": total,
        "method": "wilson",
    }


def mcnemar_exact(improved: int, regressed: int) -> float:
    """Two-sided exact McNemar test p-value for paired binary outcomes."""
    discordant = improved + regressed
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(min(improved, regressed) + 1))
    return min(1.0, 2 * tail / (2**discordant))
