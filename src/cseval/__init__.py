"""E-commerce customer-service evaluation toolkit."""

from .calibration import calibrate_judge, evaluate_judge_scores
from .rag import compare_rag_runs, evaluate_rag, run_extractive_rag

__all__ = [
    "calibrate_judge",
    "compare_rag_runs",
    "evaluate_judge_scores",
    "evaluate_rag",
    "run_extractive_rag",
]

__version__ = "0.1.0"
