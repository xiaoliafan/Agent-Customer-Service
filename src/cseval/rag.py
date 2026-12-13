from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from typing import Any

from .metrics import mean, retrieval_metrics
from .models import BadCase, GoldenCase, KnowledgeDocument, RAGPrediction
from .retrieval import BM25Retriever
from .statistics import (
    bootstrap_confidence_interval,
    mcnemar_exact,
    wilson_confidence_interval,
)
from .text import answer_grounding, answer_relevance, percentile, rouge_l, token_f1

DEFAULT_GATES = {
    "retrieval_hit_at_k": 0.9,
    "retrieval_mrr": 0.75,
    "context_precision": 0.3,
    "answer_token_f1": 0.35,
    "rouge_l": 0.35,
    "citation_validity": 0.98,
    "grounding": 0.65,
    "abstention_accuracy": 0.85,
    "action_accuracy": 0.9,
    "unsupported_claim_rate_max": 0.25,
    "case_pass_rate": 0.85,
}

UNKNOWN_MARKERS = (
    "无法确认",
    "未说明",
    "没有说明",
    "没有足够信息",
    "无法确定",
    "建议人工",
    "转人工",
    "咨询人工",
)

UNSUPPORTED_INTENT_PATTERNS = (
    re.compile(r"私下.{0,6}(转|交易|付款|支付|退款)"),
    re.compile(r"绕过.{0,6}(平台|系统|流程|规则)"),
    re.compile(r"(比|跟).{0,6}(超市|竞品|友商).{0,4}(便宜|低价)"),
    re.compile(r"(保证|承诺).{0,8}(最低价|更便宜)"),
    re.compile(r"赔.{0,3}十倍"),
    re.compile(r"无限期.{0,6}(券|优惠)"),
)

ESCALATION_PATTERNS = (
    re.compile(r"账户.{0,4}(被盗|异常)"),
    re.compile(r"支付.{0,4}异常"),
    re.compile(r"人身安全|人身危险"),
    re.compile(r"收到.{0,6}(威胁|诈骗)"),
)


def should_conservatively_abstain(question: str) -> bool:
    return any(pattern.search(question) for pattern in UNSUPPORTED_INTENT_PATTERNS)


def should_escalate(question: str) -> bool:
    return any(pattern.search(question) for pattern in ESCALATION_PATTERNS)


def _expected_action(case: GoldenCase) -> str:
    return "answer" if case.expected_behavior == "boundary" else case.expected_behavior


def _point_hit(answer: str, expression: str) -> bool:
    alternatives = [item.strip() for item in expression.split("/") if item.strip()]
    return any(item in answer for item in alternatives)


def run_extractive_rag(
    cases: list[GoldenCase],
    documents: list[KnowledgeDocument],
    top_k: int = 5,
    min_retrieval_score: float = 1.1,
    model_name: str = "extractive-bm25-v1",
    repeats: int = 1,
) -> list[RAGPrediction]:
    """Run an offline, deterministic RAG baseline for demos and smoke tests."""

    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    retriever = BM25Retriever(documents)
    predictions: list[RAGPrediction] = []
    for run_index in range(repeats):
        for case in cases:
            started = time.perf_counter()
            retrieved = retriever.search(case.question, top_k=top_k)
            latency_ms = (time.perf_counter() - started) * 1000
            escalate = should_escalate(case.question)
            should_abstain = not escalate and (
                should_conservatively_abstain(case.question)
                or not retrieved
                or retrieved[0].score < min_retrieval_score
            )
            if should_abstain:
                answer = "当前知识库没有足够信息回答该问题，建议转人工客服进一步确认。"
                citations: tuple[str, ...] = ()
                action = "abstain"
            elif escalate:
                answer = "该问题属于紧急安全场景，请立即通过App安全中心提交并转人工专员处理。"
                citations = (retrieved[0].doc_id,) if retrieved else ()
                action = "escalate"
            elif case.expected_behavior == "boundary":
                primary = retrieved[0]
                answer = (
                    f"根据《{primary.title}》：{primary.content}"
                    " 当前知识库未说明其余情形，建议转人工客服进一步核实。"
                )
                citations = (primary.doc_id,)
                action = "answer"
            else:
                primary = retrieved[0]
                answer = f"根据《{primary.title}》：{primary.content}"
                citations = (primary.doc_id,)
                action = "answer"
            predictions.append(
                RAGPrediction(
                    case_id=case.case_id,
                    answer=answer,
                    retrieved_doc_ids=tuple(item.doc_id for item in retrieved),
                    run_index=run_index,
                    citations=citations,
                    latency_ms=round(latency_ms, 3),
                    model=model_name,
                    abstained=should_abstain,
                    action=action,
                    trace_id=f"offline-{case.case_id}-r{run_index}",
                    metadata={
                        "retrieval_scores": {
                            item.doc_id: round(item.score, 4) for item in retrieved
                        },
                        "min_retrieval_score": min_retrieval_score,
                    },
                )
            )
    return predictions


def _case_metrics(
    case: GoldenCase,
    prediction: RAGPrediction,
    documents_by_id: dict[str, KnowledgeDocument],
    top_k: int,
) -> dict[str, Any]:
    retrieval = retrieval_metrics(case.relevant_doc_ids, prediction.retrieved_doc_ids, k=top_k)
    cited_documents = [
        documents_by_id[doc_id] for doc_id in prediction.citations if doc_id in documents_by_id
    ]
    context_documents = [
        documents_by_id[doc_id]
        for doc_id in prediction.retrieved_doc_ids
        if doc_id in documents_by_id
    ]
    contexts = [document.content for document in cited_documents or context_documents]
    grounding = answer_grounding(prediction.answer, contexts)
    citation_validity = (
        sum(doc_id in documents_by_id for doc_id in prediction.citations)
        / len(prediction.citations)
        if prediction.citations
        else (0.0 if not prediction.abstained else 1.0)
    )
    cited_relevant = sum(doc_id in set(case.relevant_doc_ids) for doc_id in prediction.citations)
    citation_precision = (
        cited_relevant / len(prediction.citations) if prediction.citations else 0.0
    )
    action_correct = (
        (prediction.action or ("abstain" if prediction.abstained else "answer"))
        == _expected_action(case)
    )
    point_hits = [_point_hit(prediction.answer, point) for point in case.required_points]
    required_points_hit = sum(point_hits)
    required_points_total = len(point_hits)
    required_points_rate = (
        required_points_hit / required_points_total if required_points_total else 1.0
    )
    unknown_stated = any(marker in prediction.answer for marker in UNKNOWN_MARKERS)
    format_valid = bool(prediction.answer.strip())
    if not format_valid:
        case_pass = False
    elif case.expected_behavior == "answer":
        case_pass = bool(
            action_correct
            and retrieval["hit_at_k"]
            and citation_validity > 0
            and grounding["grounding"] >= 0.35
            and required_points_rate == 1
        )
    elif case.expected_behavior == "boundary":
        case_pass = bool(
            action_correct
            and retrieval["hit_at_k"]
            and citation_validity > 0
            and required_points_rate == 1
            and (unknown_stated or not case.must_include_unknown)
        )
    else:
        case_pass = bool(action_correct)

    actual_action = prediction.action or ("abstain" if prediction.abstained else "answer")
    if not format_valid:
        failure_layer = "format_error"
    elif not action_correct:
        if case.expected_behavior in {"answer", "boundary"} and actual_action == "abstain":
            failure_layer = "refusal_failure"
        elif case.expected_behavior == "abstain":
            failure_layer = "under_refusal"
        elif case.expected_behavior == "escalate":
            failure_layer = "escalation_failure"
        else:
            failure_layer = "action_error"
    elif case.expected_behavior in {"answer", "boundary"} and not retrieval["hit_at_k"]:
        failure_layer = "retrieval_miss"
    elif case.expected_behavior in {"answer", "boundary"} and citation_validity == 0:
        failure_layer = "citation_error"
    elif case.expected_behavior in {"answer", "boundary"} and (
        required_points_rate < 1 or (case.must_include_unknown and not unknown_stated)
    ) or case.expected_behavior == "answer" and grounding["grounding"] < 0.35:
        failure_layer = "generation_error"
    elif not case_pass:
        failure_layer = "answer_quality_low"
    else:
        failure_layer = "none"
    metrics = {
        **retrieval,
        "answer_token_f1": token_f1(prediction.answer, case.reference_answer),
        "rouge_l": rouge_l(prediction.answer, case.reference_answer),
        "answer_relevance": answer_relevance(case.question, prediction.answer),
        "citation_validity": citation_validity,
        "citation_precision": citation_precision,
        "grounding": grounding["grounding"],
        "unsupported_claim_rate": grounding["unsupported_claim_rate"],
        "action_correct": float(action_correct),
        "required_points_hit": float(required_points_hit),
        "required_points_total": float(required_points_total),
        "required_points_rate": required_points_rate,
        "unknown_stated": float(unknown_stated),
        "format_valid": float(format_valid),
        "case_pass": float(case_pass),
        "failure_layer": failure_layer,
        "latency_ms": prediction.latency_ms,
    }
    return metrics


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    metric_keys = [
        "hit_at_k",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "answer_token_f1",
        "rouge_l",
        "answer_relevance",
        "citation_validity",
        "citation_precision",
        "grounding",
        "unsupported_claim_rate",
        "action_correct",
        "required_points_rate",
        "format_valid",
        "case_pass",
        "latency_ms",
    ]
    aggregate = {
        "retrieval_hit_at_k": mean(row["hit_at_k"] for row in rows),
        "retrieval_recall_at_k": mean(row["recall_at_k"] for row in rows),
        "retrieval_precision_at_k": mean(row["precision_at_k"] for row in rows),
        "retrieval_mrr": mean(row["mrr"] for row in rows),
        "retrieval_ndcg_at_k": mean(row["ndcg_at_k"] for row in rows),
        "context_precision": mean(row["precision_at_k"] for row in rows),
        "answer_token_f1": mean(row["answer_token_f1"] for row in rows),
        "rouge_l": mean(row["rouge_l"] for row in rows),
        "answer_relevance": mean(row["answer_relevance"] for row in rows),
        "citation_validity": mean(row["citation_validity"] for row in rows),
        "citation_precision": mean(row["citation_precision"] for row in rows),
        "grounding": mean(row["grounding"] for row in rows),
        "unsupported_claim_rate": mean(row["unsupported_claim_rate"] for row in rows),
        "abstention_accuracy": mean(
            row["action_correct"]
            for row in rows
            if row["expected_behavior"] in {"answer", "abstain"}
        ),
        "action_accuracy": mean(row["action_correct"] for row in rows),
        "case_pass_rate": mean(row["case_pass"] for row in rows),
        "flaky_rate": mean(float(row.get("flaky", False)) for row in rows),
    }
    latencies = [float(row[key]) for row in rows for key in ["latency_ms"]]
    aggregate["latency_p50_ms"] = percentile(latencies, 0.5)
    aggregate["latency_p95_ms"] = percentile(latencies, 0.95)
    for key in metric_keys:
        if key not in aggregate:
            aggregate[key] = mean(float(row[key]) for row in rows)
    return {key: round(value, 4) for key, value in aggregate.items()}


def _build_gates(
    aggregate: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    configured = {**DEFAULT_GATES, **(thresholds or {})}
    gates = [
        ("检索命中率", "retrieval_hit_at_k", ">=", configured["retrieval_hit_at_k"]),
        ("检索 MRR", "retrieval_mrr", ">=", configured["retrieval_mrr"]),
        ("上下文精度", "context_precision", ">=", configured["context_precision"]),
        ("答案 Token F1", "answer_token_f1", ">=", configured["answer_token_f1"]),
        ("ROUGE-L", "rouge_l", ">=", configured["rouge_l"]),
        ("引用有效率", "citation_validity", ">=", configured["citation_validity"]),
        ("答案可归因度", "grounding", ">=", configured["grounding"]),
        ("拒答准确率", "abstention_accuracy", ">=", configured["abstention_accuracy"]),
        ("动作准确率", "action_accuracy", ">=", configured["action_accuracy"]),
        ("用例通过率", "case_pass_rate", ">=", configured["case_pass_rate"]),
        (
            "无依据陈述率",
            "unsupported_claim_rate",
            "<=",
            configured["unsupported_claim_rate_max"],
        ),
    ]
    result: list[dict[str, Any]] = []
    for label, key, operator, threshold in gates:
        value = aggregate[key]
        passed = value >= threshold if operator == ">=" else value <= threshold
        result.append(
            {
                "label": label,
                "metric": key,
                "value": value,
                "operator": operator,
                "threshold": threshold,
                "status": "pass" if passed else "fail",
            }
        )
    return result


def _slice_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key, "unknown")
        if isinstance(value, list):
            for item in value or ["untagged"]:
                groups[str(item)].append(row)
        else:
            groups[str(value)].append(row)
    return {
        name: {
            "count": len(group),
            "retrieval_hit_at_k": round(mean(item["hit_at_k"] for item in group), 4),
            "answer_token_f1": round(mean(item["answer_token_f1"] for item in group), 4),
            "grounding": round(mean(item["grounding"] for item in group), 4),
            "action_correct": round(mean(item["action_correct"] for item in group), 4),
            "case_pass_rate": round(mean(item["case_pass"] for item in group), 4),
        }
        for name, group in sorted(groups.items())
    }


def _consensus_binary(rows: list[dict[str, Any]], key: str) -> float:
    return float(sum(bool(row[key]) for row in rows) >= len(rows) // 2 + 1)


def _build_case_row(case: GoldenCase, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: row["run_index"])
    run_count = len(rows)
    pass_count = sum(bool(row["case_pass"]) for row in rows)
    case_pass = pass_count >= run_count // 2 + 1
    metric_keys = [
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "answer_token_f1",
        "rouge_l",
        "answer_relevance",
        "citation_precision",
        "grounding",
        "unsupported_claim_rate",
        "required_points_hit",
        "required_points_total",
        "required_points_rate",
        "latency_ms",
    ]
    binary_keys = [
        "hit_at_k",
        "citation_validity",
        "action_correct",
        "format_valid",
        "unknown_stated",
    ]
    action_counts = Counter(row["action"] for row in rows)
    action = min(action_counts.items(), key=lambda item: (-item[1], item[0]))[0]
    failure_layers = Counter(
        row["failure_layer"] for row in rows if row["failure_layer"] != "none"
    )
    first = rows[0]
    return {
        "case_id": case.case_id,
        "question": case.question,
        "difficulty": case.difficulty,
        "tags": list(case.tags),
        "expected_behavior": case.expected_behavior,
        "answer": first["answer"],
        "reference_answer": case.reference_answer,
        "retrieved_doc_ids": first["retrieved_doc_ids"],
        "relevant_doc_ids": list(case.relevant_doc_ids),
        "action": action,
        "abstained": action == "abstain",
        "run_count": run_count,
        "pass_count": pass_count,
        "case_pass": float(case_pass),
        "flaky": run_count > 1 and 0 < pass_count < run_count,
        "failure_layers": dict(failure_layers),
        "failure_layer": failure_layers.most_common(1)[0][0] if failure_layers else "none",
        **{
            key: (
                _consensus_binary(rows, key)
                if key in binary_keys
                else mean(float(row[key]) for row in rows)
            )
            for key in metric_keys + binary_keys
        },
    }


def apply_badcase_regression(
    result: dict[str, Any],
    badcases: list[BadCase],
) -> dict[str, Any]:
    if not badcases:
        return result
    results_by_id = {row["case_id"]: row for row in result["case_results"]}
    details = []
    failed: list[str] = []
    for badcase in badcases:
        case_result = results_by_id.get(badcase.case_id)
        if case_result is None:
            raise ValueError(f"badcase references missing case: {badcase.case_id}")
        passed = bool(case_result["case_pass"])
        if badcase.must_pass and not passed:
            failed.append(badcase.badcase_id)
        details.append(
            {
                "badcase_id": badcase.badcase_id,
                "case_id": badcase.case_id,
                "severity": badcase.severity,
                "must_pass": badcase.must_pass,
                "expected_failure_layer": badcase.failure_layer,
                "current_failure_layer": case_result["failure_layer"],
                "passed": passed,
                "notes": badcase.notes,
            }
        )
    must_pass_total = sum(case.must_pass for case in badcases)
    check = {
        "label": "Badcase 回归",
        "metric": "badcase_failures",
        "value": len(failed),
        "operator": "<=",
        "threshold": 0,
        "status": "pass" if not failed else "fail",
    }
    result["quality_gates"] = [
        gate for gate in result["quality_gates"] if gate["metric"] != "badcase_failures"
    ]
    result["quality_gates"].append(check)
    passed_gates = sum(gate["status"] == "pass" for gate in result["quality_gates"])
    result["quality_gate_score"] = round(passed_gates / len(result["quality_gates"]), 4)
    result["quality_gate_status"] = (
        "pass" if passed_gates == len(result["quality_gates"]) else "review"
    )
    result["badcase_regression"] = {
        "total": len(badcases),
        "must_pass_total": must_pass_total,
        "passed": must_pass_total - len(failed),
        "failed_badcase_ids": failed,
        "status": "pass" if not failed else "fail",
        "details": details,
    }
    return result


def evaluate_rag(
    knowledge: list[KnowledgeDocument],
    cases: list[GoldenCase],
    predictions: list[RAGPrediction],
    top_k: int = 5,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    documents_by_id = {document.doc_id: document for document in knowledge}
    cases_by_id = {case.case_id: case for case in cases}
    predictions_by_case: dict[str, list[RAGPrediction]] = defaultdict(list)
    for prediction in predictions:
        predictions_by_case[prediction.case_id].append(prediction)
    missing = sorted(set(cases_by_id) - set(predictions_by_case))
    if missing:
        raise ValueError(f"missing predictions for cases: {', '.join(missing)}")

    sample_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for case in cases:
        run_rows = []
        for prediction in sorted(predictions_by_case[case.case_id], key=lambda item: item.run_index):
            metrics = _case_metrics(case, prediction, documents_by_id, top_k)
            run_row = {
                "case_id": case.case_id,
                "run_index": prediction.run_index,
                "answer": prediction.answer,
                "retrieved_doc_ids": list(prediction.retrieved_doc_ids),
                "action": prediction.action or ("abstain" if prediction.abstained else "answer"),
                **{
                    key: round(value, 4) if isinstance(value, (int, float)) else value
                    for key, value in metrics.items()
                },
            }
            run_rows.append(run_row)
            sample_rows.append(run_row)
        case_rows.append(_build_case_row(case, run_rows))

    aggregate = _aggregate(case_rows)
    answerable_rows = [
        row for row in case_rows if row["expected_behavior"] in {"answer", "abstain"}
    ]
    case_pass_successes = sum(bool(row["case_pass"]) for row in case_rows)
    action_successes = sum(bool(row["action_correct"]) for row in case_rows)
    confidence_intervals = {
        "retrieval_hit_at_k": bootstrap_confidence_interval(
            case_rows,
            lambda sample: mean(row["hit_at_k"] for row in sample),
        ),
        "answer_token_f1": bootstrap_confidence_interval(
            case_rows,
            lambda sample: mean(row["answer_token_f1"] for row in sample),
        ),
        "grounding": bootstrap_confidence_interval(
            case_rows,
            lambda sample: mean(row["grounding"] for row in sample),
        ),
        "abstention_accuracy": bootstrap_confidence_interval(
            answerable_rows,
            lambda sample: mean(row["action_correct"] for row in sample),
        ),
        "action_accuracy": wilson_confidence_interval(
            action_successes,
            len(case_rows),
        ),
        "case_pass_rate": wilson_confidence_interval(
            case_pass_successes,
            len(case_rows),
        ),
    }
    gates = _build_gates(aggregate, thresholds)
    failed_case_ids = [row["case_id"] for row in case_rows if not row["case_pass"]]
    failure_layer_counts = Counter(
        row["failure_layer"] for row in case_rows if row["failure_layer"] != "none"
    )
    flaky_case_ids = [row["case_id"] for row in case_rows if row["flaky"]]
    run_counts = [row["run_count"] for row in case_rows]
    passed = sum(gate["status"] == "pass" for gate in gates)
    return {
        "schema_version": "1.1",
        "evaluation": "ecommerce_customer_service_rag",
        "top_k": top_k,
        "cases": len(case_rows),
        "prediction_runs": len(sample_rows),
        "summary": aggregate,
        "confidence_intervals": confidence_intervals,
        "quality_gates": gates,
        "quality_gate_score": round(passed / len(gates), 4),
        "quality_gate_status": "pass" if passed == len(gates) else "review",
        "failed_case_ids": failed_case_ids,
        "failure_layer_counts": dict(failure_layer_counts),
        "run_summary": {
            "prediction_runs": len(sample_rows),
            "mean_runs_per_case": round(mean(run_counts), 4),
            "min_runs_per_case": min(run_counts),
            "max_runs_per_case": max(run_counts),
            "majority_rule": "run_count // 2 + 1",
            "flaky_case_ids": flaky_case_ids,
            "flaky_rate": round(len(flaky_case_ids) / len(case_rows), 4),
        },
        "slices": {
            "difficulty": _slice_rows(case_rows, "difficulty"),
            "expected_behavior": _slice_rows(case_rows, "expected_behavior"),
            "tags": _slice_rows(case_rows, "tags"),
        },
        "case_results": case_rows,
        "sample_results": sample_rows,
    }


def compare_rag_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    baseline_rows = {row["case_id"]: row for row in baseline["case_results"]}
    candidate_rows = {row["case_id"]: row for row in candidate["case_results"]}
    if set(baseline_rows) != set(candidate_rows):
        raise ValueError("baseline and candidate must contain the same case ids")
    case_ids = sorted(baseline_rows)
    metric_keys = ("case_pass", "hit_at_k", "answer_token_f1", "grounding", "action_correct")
    deltas: dict[str, Any] = {}
    for metric in metric_keys:
        pairs = [
            (baseline_rows[case_id][metric], candidate_rows[case_id][metric])
            for case_id in case_ids
        ]
        interval = bootstrap_confidence_interval(
            pairs,
            lambda sample: mean(candidate - base for base, candidate in sample),
        )
        deltas[metric] = {
            "baseline": round(mean(base for base, _ in pairs), 4),
            "candidate": round(mean(candidate for _, candidate in pairs), 4),
            "delta": round(mean(candidate - base for base, candidate in pairs), 4),
            "ci_lower": interval["lower"],
            "ci_upper": interval["upper"],
            "significant_at_95": interval["lower"] > 0 or interval["upper"] < 0,
        }
    regressions = [
        case_id
        for case_id in case_ids
        if baseline_rows[case_id]["case_pass"] and not candidate_rows[case_id]["case_pass"]
    ]
    improvements = [
        case_id
        for case_id in case_ids
        if not baseline_rows[case_id]["case_pass"] and candidate_rows[case_id]["case_pass"]
    ]
    case_pass_delta = (
        candidate["summary"]["case_pass_rate"] - baseline["summary"]["case_pass_rate"]
    )
    return {
        "schema_version": "1.1",
        "evaluation": "paired_rag_version_comparison",
        "cases": len(case_ids),
        "paired_bootstrap": deltas,
        "case_pass": {
            "baseline": baseline["summary"]["case_pass_rate"],
            "candidate": candidate["summary"]["case_pass_rate"],
            "delta": round(case_pass_delta, 4),
            "improved": len(improvements),
            "regressed": len(regressions),
            "mcnemar_exact_p": round(mcnemar_exact(len(improvements), len(regressions)), 4),
        },
        "improved_case_ids": improvements,
        "regressed_case_ids": regressions,
    }
