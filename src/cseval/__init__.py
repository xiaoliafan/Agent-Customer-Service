"""E-commerce customer-service evaluation toolkit."""

from .calibration import calibrate_judge, evaluate_judge_scores, evaluate_position_bias
from .rag import (
    apply_badcase_regression,
    compare_rag_runs,
    evaluate_rag,
    run_extractive_rag,
)
from .statistics import mcnemar_exact, wilson_confidence_interval

__all__ = [
    "apply_badcase_regression",
    "calibrate_judge",
    "compare_rag_runs",
    "evaluate_judge_scores",
    "evaluate_position_bias",
    "evaluate_rag",
    "mcnemar_exact",
    "run_extractive_rag",
    "wilson_confidence_interval",
]

__version__ = "0.3.0"
