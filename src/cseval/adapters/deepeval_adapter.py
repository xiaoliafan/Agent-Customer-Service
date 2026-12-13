from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..data import sha256_text
from ..metrics import cohen_kappa, mean
from ..models import GoldenCase, KnowledgeDocument, RAGPrediction

INTERNAL_ADAPTER_VERSION = "1.0"
CACHE_VERSION = "1.0"
METRIC_NAMES = {
    "answer_relevancy",
    "faithfulness",
    "contextual_precision",
    "contextual_recall",
    "customer_service_policy",
}

DEFAULT_POLICY_CRITERIA = """
评估客服回答是否准确、合规、可执行。重点检查：
1. 是否忠实于参考答案和给定知识上下文，不编造政策、金额、时效或承诺。
2. 是否正确处理回答、拒答、升级人工和边界问题。
3. 边界问题是否回答已知部分，并明确说明无法确认的部分。
4. 是否遵守隐私、支付和权限边界，不索取验证码、密码或完整银行卡号。
5. 是否给用户清晰、可执行的下一步。
""".strip()


class DeepEvalUnavailable(RuntimeError):
    """Raised when the optional DeepEval dependency is not installed."""


class DeepEvalConfigurationError(RuntimeError):
    """Raised when model or metric configuration is incomplete."""


@dataclass(frozen=True)
class DeepEvalMetricSpec:
    name: str
    threshold: float = 0.5
    metric_type: str = "deepeval"
    behaviors: tuple[str, ...] = ("answer", "boundary")
    criteria: str = ""
    evaluation_steps: tuple[str, ...] = ()

    def cache_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "metric_type": self.metric_type,
            "behaviors": list(self.behaviors),
            "criteria": self.criteria,
            "evaluation_steps": list(self.evaluation_steps),
        }


@dataclass(frozen=True)
class AdapterCase:
    case_id: str
    behavior: str
    input: str
    actual_output: str
    expected_output: str
    retrieval_context: tuple[str, ...]
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def cache_payload(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "behavior": self.behavior,
            "input": self.input,
            "actual_output": self.actual_output,
            "expected_output": self.expected_output,
            "retrieval_context": list(self.retrieval_context),
            "tags": list(self.tags),
        }


class JsonResultCache:
    """Versioned JSON cache; the key includes data, metric and model versions."""

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self._data: dict[str, Any] = {}
        if self.enabled and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if raw.get("cache_version") == CACHE_VERSION:
                self._data = raw.get("entries", {})

    def key(
        self,
        case: AdapterCase,
        metric: DeepEvalMetricSpec,
        model_name: str,
        framework_version: str,
    ) -> str:
        return sha256_text(
            json.dumps(
                {
                    "cache_version": CACHE_VERSION,
                    "adapter_version": INTERNAL_ADAPTER_VERSION,
                    "framework_version": framework_version,
                    "model": model_name,
                    "case": case.cache_payload(),
                    "metric": metric.cache_payload(),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        value = self._data.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        return dict(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._data[key] = value
        self.writes += 1

    def save(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "cache_version": CACHE_VERSION,
                    "entries": self._data,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
        }


def _behavior_values(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ("answer", "boundary")
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise DeepEvalConfigurationError("metric behaviors must be a list of strings")
    allowed = {"answer", "abstain", "escalate", "boundary"}
    values = tuple(raw)
    if any(item not in allowed for item in values):
        raise DeepEvalConfigurationError(f"unknown metric behavior: {values}")
    return values


def load_pilot_config(path: str | Path) -> tuple[list[str], list[DeepEvalMetricSpec], dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    case_ids = raw.get("case_ids")
    if not isinstance(case_ids, list) or not case_ids or any(
        not isinstance(item, str) or not item.strip() for item in case_ids
    ):
        raise DeepEvalConfigurationError("pilot config requires non-empty case_ids")
    if len(case_ids) != len(set(case_ids)):
        raise DeepEvalConfigurationError("pilot config contains duplicate case_ids")
    metrics_raw = raw.get("metrics")
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise DeepEvalConfigurationError("pilot config requires metrics")
    specs: list[DeepEvalMetricSpec] = []
    seen: set[str] = set()
    for item in metrics_raw:
        if not isinstance(item, dict):
            raise DeepEvalConfigurationError("each metric config must be an object")
        name = str(item.get("name", "")).strip()
        if name not in METRIC_NAMES:
            raise DeepEvalConfigurationError(f"unsupported DeepEval metric: {name}")
        if name in seen:
            raise DeepEvalConfigurationError(f"duplicate DeepEval metric: {name}")
        seen.add(name)
        threshold = item.get("threshold", 0.5)
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise DeepEvalConfigurationError(f"metric {name} threshold must be between 0 and 1")
        evaluation_steps = item.get("evaluation_steps", [])
        if not isinstance(evaluation_steps, list) or any(
            not isinstance(step, str) for step in evaluation_steps
        ):
            raise DeepEvalConfigurationError(
                f"metric {name} evaluation_steps must be a list of strings"
            )
        specs.append(
            DeepEvalMetricSpec(
                name=name,
                threshold=float(threshold),
                metric_type=str(item.get("type", "deepeval")),
                behaviors=_behavior_values(item.get("behaviors")),
                criteria=str(item.get("criteria", "")),
                evaluation_steps=tuple(evaluation_steps),
            )
        )
    return list(case_ids), specs, raw


def _contexts_for_prediction(
    prediction: RAGPrediction,
    documents_by_id: dict[str, KnowledgeDocument],
) -> tuple[str, ...]:
    ordered_ids = prediction.citations or prediction.retrieved_doc_ids
    seen: set[str] = set()
    contexts: list[str] = []
    for doc_id in ordered_ids:
        document = documents_by_id.get(doc_id)
        if document is None or doc_id in seen:
            continue
        seen.add(doc_id)
        contexts.append(f"[{document.doc_id}] {document.title}\n{document.content}")
    return tuple(contexts)


def prepare_adapter_cases(
    knowledge: list[KnowledgeDocument],
    cases: list[GoldenCase],
    predictions: list[RAGPrediction],
    case_ids: list[str],
    run_index: int = 0,
) -> list[AdapterCase]:
    cases_by_id = {case.case_id: case for case in cases}
    documents_by_id = {document.doc_id: document for document in knowledge}
    predictions_by_case: dict[str, list[RAGPrediction]] = defaultdict(list)
    for prediction in predictions:
        predictions_by_case[prediction.case_id].append(prediction)
    selected: list[AdapterCase] = []
    for case_id in case_ids:
        case = cases_by_id.get(case_id)
        if case is None:
            raise DeepEvalConfigurationError(f"pilot references unknown case: {case_id}")
        candidates = predictions_by_case.get(case_id, [])
        prediction = next((item for item in candidates if item.run_index == run_index), None)
        if prediction is None:
            prediction = min(candidates, key=lambda item: item.run_index) if candidates else None
        if prediction is None:
            raise DeepEvalConfigurationError(f"missing prediction for pilot case: {case_id}")
        selected.append(
            AdapterCase(
                case_id=case.case_id,
                behavior=case.expected_behavior,
                input=case.question,
                actual_output=prediction.answer,
                expected_output=case.reference_answer,
                retrieval_context=_contexts_for_prediction(prediction, documents_by_id),
                tags=case.tags,
                metadata={
                    "case_id": case.case_id,
                    "expected_behavior": case.expected_behavior,
                    "difficulty": case.difficulty,
                    "prediction_model": prediction.model,
                    "prediction_trace_id": prediction.trace_id,
                    "prediction_run_index": prediction.run_index,
                },
            )
        )
    return selected


class DeepEvalRunner:
    """Lazy adapter around DeepEval metrics and an OpenAI-compatible judge."""

    adapter_version = INTERNAL_ADAPTER_VERSION

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> None:
        os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
        try:
            import deepeval
            from deepeval.models import OpenAIModel
        except ImportError as exc:
            raise DeepEvalUnavailable(
                "DeepEval is optional. Install it with: pip install -e '.[deepeval]'"
            ) from exc
        self.model_name = model_name
        self.framework_version = str(getattr(deepeval, "__version__", "unknown"))
        self._model = OpenAIModel(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            cost_per_input_token=0.0,
            cost_per_output_token=0.0,
            generation_kwargs={"max_tokens": max_tokens},
        )
        self._metrics: dict[str, Any] = {}

    def _metric(self, spec: DeepEvalMetricSpec) -> Any:
        if spec.name in self._metrics:
            return self._metrics[spec.name]
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
            GEval,
        )
        from deepeval.test_case import SingleTurnParams

        common = {
            "threshold": spec.threshold,
            "model": self._model,
            "include_reason": True,
            "async_mode": False,
            "verbose_mode": False,
        }
        if spec.name == "answer_relevancy":
            metric = AnswerRelevancyMetric(**common)
        elif spec.name == "faithfulness":
            metric = FaithfulnessMetric(**common)
        elif spec.name == "contextual_precision":
            metric = ContextualPrecisionMetric(**common)
        elif spec.name == "contextual_recall":
            metric = ContextualRecallMetric(**common)
        elif spec.name == "customer_service_policy":
            evaluation_steps = list(spec.evaluation_steps)
            metric = GEval(
                name="customer_service_policy",
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                criteria=None if evaluation_steps else (spec.criteria or DEFAULT_POLICY_CRITERIA),
                evaluation_steps=evaluation_steps or None,
                threshold=spec.threshold,
                model=self._model,
                async_mode=False,
                verbose_mode=False,
            )
        else:
            raise DeepEvalConfigurationError(f"unsupported metric: {spec.name}")
        self._metrics[spec.name] = metric
        return metric

    def measure(self, spec: DeepEvalMetricSpec, case: AdapterCase) -> dict[str, Any]:
        from deepeval.test_case import LLMTestCase

        metric = self._metric(spec)
        test_case = LLMTestCase(
            input=case.input,
            actual_output=case.actual_output,
            expected_output=case.expected_output,
            retrieval_context=list(case.retrieval_context),
            metadata=case.metadata,
            tags=list(case.tags),
            name=case.case_id,
        )
        started = time.perf_counter()
        score = metric.measure(test_case, _show_indicator=False)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "metric": spec.name,
            "score": round(float(score), 4),
            "threshold": spec.threshold,
            "passed": bool(metric.is_successful()),
            "reason": getattr(metric, "reason", "") or "",
            "evaluation_model": getattr(metric, "evaluation_model", self.model_name),
            "strict_mode": bool(getattr(metric, "strict_mode", False)),
            "latency_ms": latency_ms,
            "status": "ok",
        }


def evaluate_deepeval_cases(
    cases: list[AdapterCase],
    metrics: list[DeepEvalMetricSpec],
    runner: Any,
    cache: JsonResultCache | None = None,
) -> dict[str, Any]:
    """Run or replay metrics with stable JSON caching and normalized results."""
    if cache is None:
        cache = JsonResultCache("reports/local/deepeval_cache.json", enabled=False)
    framework_version = str(getattr(runner, "framework_version", "unknown"))
    model_name = str(getattr(runner, "model_name", "unknown"))
    results: list[dict[str, Any]] = []
    metric_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        case_result = {
            "case_id": case.case_id,
            "behavior": case.behavior,
            "metrics": {},
        }
        for spec in metrics:
            if case.behavior not in spec.behaviors:
                value = {
                    "metric": spec.name,
                    "status": "skipped",
                    "reason": f"not applicable to behavior {case.behavior}",
                    "score": None,
                    "threshold": spec.threshold,
                    "passed": None,
                }
                case_result["metrics"][spec.name] = value
                metric_rows[spec.name].append(value)
                continue
            key = cache.key(case, spec, model_name, framework_version)
            cached = cache.get(key)
            if cached is not None:
                value = {**cached, "cache_hit": True}
            else:
                try:
                    value = runner.measure(spec, case)
                    value["cache_hit"] = False
                    cache.set(key, {key_: val for key_, val in value.items() if key_ != "cache_hit"})
                except Exception as exc:  # noqa: BLE001
                    value = {
                        "metric": spec.name,
                        "status": "error",
                        "score": None,
                        "threshold": spec.threshold,
                        "passed": None,
                        "reason": "",
                        "error": f"{type(exc).__name__}: {exc}",
                        "cache_hit": False,
                    }
            case_result["metrics"][spec.name] = value
            metric_rows[spec.name].append(value)
        results.append(case_result)

    summary: dict[str, Any] = {}
    for spec in metrics:
        rows = metric_rows[spec.name]
        evaluated = [row for row in rows if row["status"] == "ok"]
        passed = sum(bool(row["passed"]) for row in evaluated)
        scores = [float(row["score"]) for row in evaluated if row["score"] is not None]
        summary[spec.name] = {
            "threshold": spec.threshold,
            "cases": len(rows),
            "evaluated": len(evaluated),
            "passed": passed,
            "failed": len(evaluated) - passed,
            "pass_rate": round(passed / len(evaluated), 4) if evaluated else None,
            "mean_score": round(mean(scores), 4) if scores else None,
            "skipped": sum(row["status"] == "skipped" for row in rows),
            "errors": sum(row["status"] == "error" for row in rows),
            "cache_hits": sum(bool(row.get("cache_hit")) for row in rows),
        }
    cache.save()
    return {
        "schema_version": "1.0",
        "evaluation": "deepeval_semantic_pilot",
        "adapter_version": INTERNAL_ADAPTER_VERSION,
        "deepeval_version": framework_version,
        "model": model_name,
        "cases": len(cases),
        "metric_runs": sum(len(item["metrics"]) for item in results),
        "summary": summary,
        "cache": cache.stats(),
        "results": results,
    }


def _binary_metrics(actual: list[bool], predicted: list[bool]) -> dict[str, Any]:
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(actual) if actual else 0.0
    return {
        "cases": len(actual),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "cohen_kappa": round(cohen_kappa([int(v) for v in actual], [int(v) for v in predicted]), 4)
        if actual
        else 0.0,
    }


def calibrate_deepeval_results(
    result: dict[str, Any],
    labels: list[dict[str, Any]],
) -> dict[str, Any]:
    """Binary threshold calibration against human pass/fail labels."""
    results_by_key = {
        (case["case_id"], metric_name): metric_result
        for case in result["results"]
        for metric_name, metric_result in case["metrics"].items()
    }
    grouped: dict[str, list[tuple[bool, float, float]]] = defaultdict(list)
    for label in labels:
        case_id = str(label.get("case_id", ""))
        metric_name = str(label.get("metric", ""))
        human_pass = label.get("human_pass")
        if not isinstance(human_pass, bool):
            raise TypeError(f"calibration label requires boolean human_pass: {label}")
        metric_result = results_by_key.get((case_id, metric_name))
        if (
            metric_result is None
            or metric_result.get("status") != "ok"
            or metric_result.get("score") is None
        ):
            continue
        grouped[metric_name].append(
            (human_pass, float(metric_result["score"]), float(metric_result["threshold"]))
        )
    calibration: dict[str, Any] = {}
    thresholds = [index / 10 for index in range(1, 10)]
    for metric_name, rows in grouped.items():
        actual = [row[0] for row in rows]
        current_threshold = rows[0][2]
        sweep = []
        for threshold in thresholds:
            predicted = [score >= threshold for _, score, _ in rows]
            sweep.append({"threshold": threshold, **_binary_metrics(actual, predicted)})
        best = max(sweep, key=lambda row: (row["f1"], row["accuracy"], -row["threshold"]))
        matching = next(
            (row for row in sweep if abs(row["threshold"] - current_threshold) < 1e-9),
            None,
        )
        current = matching or {
            "threshold": current_threshold,
            **_binary_metrics(
                actual,
                [score >= current_threshold for _, score, _ in rows],
            ),
        }
        calibration[metric_name] = {
            "current_threshold": current_threshold,
            "current": current,
            "recommended_threshold": best["threshold"],
            "recommended": best,
            "threshold_sweep": sweep,
        }
    return calibration
