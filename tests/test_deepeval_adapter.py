from __future__ import annotations

import json
import os

import pytest

from cseval.adapters.deepeval_adapter import (
    AdapterCase,
    DeepEvalMetricSpec,
    DeepEvalRunner,
    JsonResultCache,
    calibrate_deepeval_results,
    evaluate_deepeval_cases,
    load_pilot_config,
    prepare_adapter_cases,
)
from cseval.cli import _load_env_file
from cseval.data import load_jsonl, parse_golden_cases, parse_knowledge_documents
from cseval.rag import run_extractive_rag


class CountingRunner:
    model_name = "fake-judge"
    framework_version = "fake-version"

    def __init__(self) -> None:
        self.calls = 0

    def measure(self, spec: DeepEvalMetricSpec, case: AdapterCase) -> dict:
        self.calls += 1
        return {
            "metric": spec.name,
            "score": 0.9 if case.behavior == "answer" else 0.8,
            "threshold": spec.threshold,
            "passed": True,
            "reason": "fake",
            "evaluation_model": self.model_name,
            "strict_mode": False,
            "latency_ms": 1.0,
            "status": "ok",
        }


def default_inputs():
    knowledge = parse_knowledge_documents(
        load_jsonl("data/knowledge_base/ecommerce_policy.jsonl"),
        "knowledge",
    )
    cases = parse_golden_cases(
        load_jsonl("data/golden/qa_golden.jsonl"),
        "cases",
        {document.doc_id for document in knowledge},
    )
    predictions = run_extractive_rag(cases, knowledge)
    return knowledge, cases, predictions


def test_load_pilot_config_has_ten_representative_cases() -> None:
    case_ids, metrics, raw = load_pilot_config("configs/deepeval_pilot.json")
    assert len(case_ids) == 10
    assert len(metrics) == 5
    assert raw["case_ids"][-1] == "cs-026"
    assert {metric.name for metric in metrics} == {
        "answer_relevancy",
        "faithfulness",
        "contextual_precision",
        "contextual_recall",
        "customer_service_policy",
    }


def test_prepare_adapter_cases_joins_retrieved_document_context() -> None:
    knowledge, cases, predictions = default_inputs()
    adapter_cases = prepare_adapter_cases(
        knowledge,
        cases,
        predictions,
        ["cs-001", "cs-026"],
    )
    assert [case.case_id for case in adapter_cases] == ["cs-001", "cs-026"]
    assert "标准配送时效" in adapter_cases[0].retrieval_context[0]
    assert adapter_cases[1].behavior == "boundary"
    assert "未说明" in adapter_cases[1].actual_output


def test_cache_reuses_results_without_calling_runner(tmp_path) -> None:
    knowledge, cases, predictions = default_inputs()
    adapter_cases = prepare_adapter_cases(knowledge, cases, predictions, ["cs-001"])
    metrics = [
        DeepEvalMetricSpec("answer_relevancy", threshold=0.7),
        DeepEvalMetricSpec("faithfulness", threshold=0.7),
    ]
    cache_path = tmp_path / "cache.json"
    first_runner = CountingRunner()
    first = evaluate_deepeval_cases(
        adapter_cases,
        metrics,
        first_runner,
        cache=JsonResultCache(cache_path),
    )
    assert first_runner.calls == 2
    assert first["cache"]["misses"] == 2
    assert first["cache"]["writes"] == 2

    class NeverCallRunner(CountingRunner):
        def measure(self, spec: DeepEvalMetricSpec, case: AdapterCase) -> dict:
            raise AssertionError("cache miss")

    second = evaluate_deepeval_cases(
        adapter_cases,
        metrics,
        NeverCallRunner(),
        cache=JsonResultCache(cache_path),
    )
    assert second["cache"]["hits"] == 2
    assert second["summary"]["answer_relevancy"]["passed"] == 1


def test_calibration_sweep_recommends_threshold() -> None:
    result = {
        "results": [
            {
                "case_id": f"c{index}",
                "behavior": "answer",
                "metrics": {
                    "customer_service_policy": {
                        "status": "ok",
                        "score": score,
                        "threshold": 0.5,
                    }
                },
            }
            for index, score in enumerate([0.9, 0.8, 0.4, 0.3])
        ]
    }
    labels = [
        {"case_id": "c0", "metric": "customer_service_policy", "human_pass": True},
        {"case_id": "c1", "metric": "customer_service_policy", "human_pass": True},
        {"case_id": "c2", "metric": "customer_service_policy", "human_pass": False},
        {"case_id": "c3", "metric": "customer_service_policy", "human_pass": False},
    ]
    calibration = calibrate_deepeval_results(result, labels)
    metric = calibration["customer_service_policy"]
    assert metric["current"]["f1"] == 1.0
    assert metric["recommended_threshold"] >= 0.5


@pytest.mark.deepeval
def test_deepeval_runner_constructs_optional_metrics_without_api_call() -> None:
    pytest.importorskip("deepeval")
    _, metrics, _ = load_pilot_config("configs/deepeval_pilot.json")
    runner = DeepEvalRunner(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://example.invalid/v1",
    )
    assert [runner._metric(spec).__name__ for spec in metrics] == [
        "Answer Relevancy",
        "Faithfulness",
        "Contextual Precision",
        "Contextual Recall",
        "customer_service_policy [GEval]",
    ]


def test_dry_run_output_contract(tmp_path) -> None:
    knowledge, cases, predictions = default_inputs()
    adapter_cases = prepare_adapter_cases(knowledge, cases, predictions, ["cs-001"])
    payload = {
        "cases": len(adapter_cases),
        "prepared_cases": [case.cache_payload() for case in adapter_cases],
    }
    path = tmp_path / "dry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["cases"] == 1


def test_cli_loads_env_without_overriding_existing_values(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "CSEVAL_TEST_KEY=from_file\nCSEVAL_EXISTING_KEY=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CSEVAL_TEST_KEY", raising=False)
    monkeypatch.setenv("CSEVAL_EXISTING_KEY", "from_shell")
    _load_env_file(env_path)
    assert os.environ["CSEVAL_TEST_KEY"] == "from_file"
    assert os.environ["CSEVAL_EXISTING_KEY"] == "from_shell"
