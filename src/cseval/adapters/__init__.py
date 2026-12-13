"""Optional integrations for external evaluation frameworks."""

from .deepeval_adapter import (
    INTERNAL_ADAPTER_VERSION,
    AdapterCase,
    DeepEvalMetricSpec,
    DeepEvalRunner,
    JsonResultCache,
    calibrate_deepeval_results,
    evaluate_deepeval_cases,
    load_pilot_config,
    prepare_adapter_cases,
)

__all__ = [
    "INTERNAL_ADAPTER_VERSION",
    "AdapterCase",
    "DeepEvalMetricSpec",
    "DeepEvalRunner",
    "JsonResultCache",
    "calibrate_deepeval_results",
    "evaluate_deepeval_cases",
    "load_pilot_config",
    "prepare_adapter_cases",
]
