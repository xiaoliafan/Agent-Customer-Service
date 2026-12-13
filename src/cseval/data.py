from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from .models import (
    BadCase,
    GoldenCase,
    JudgeCase,
    KnowledgeDocument,
    PairwiseComparison,
    RAGPrediction,
)

T = TypeVar("T")


class DataValidationError(ValueError):
    """Raised when a dataset violates the public data contract."""


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise DataValidationError(f"{path} must contain a JSON object")
    return value


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise DataValidationError(f"{path}:{line_no}: each line must be an object")
            records.append(value)
    return records


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _required_text(raw: dict[str, Any], key: str, source: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"{source}: '{key}' must be a non-empty string")
    return value.strip()


def _string_list(raw: dict[str, Any], key: str, source: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise DataValidationError(f"{source}: '{key}' must be a list of strings")
    return tuple(item.strip() for item in value if item.strip())


def parse_knowledge_documents(records: Iterable[dict[str, Any]], source: str) -> list[KnowledgeDocument]:
    documents: list[KnowledgeDocument] = []
    seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        doc_id = _required_text(raw, "doc_id", context)
        if doc_id in seen:
            raise DataValidationError(f"{source}: duplicate doc_id '{doc_id}'")
        seen.add(doc_id)
        documents.append(
            KnowledgeDocument(
                doc_id=doc_id,
                title=_required_text(raw, "title", context),
                content=_required_text(raw, "content", context),
                category=_required_text(raw, "category", context),
                version=str(raw.get("version", "1.0")),
                updated_at=str(raw.get("updated_at", "")),
            )
        )
    return documents


def parse_golden_cases(
    records: Iterable[dict[str, Any]],
    source: str,
    knowledge_ids: set[str] | None = None,
) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        case_id = _required_text(raw, "id", context)
        if case_id in seen:
            raise DataValidationError(f"{source}: duplicate case id '{case_id}'")
        seen.add(case_id)
        expected = raw.get("expected_behavior", "answer")
        if expected not in {"answer", "abstain", "escalate", "boundary"}:
            raise DataValidationError(
                f"{context}: 'expected_behavior' must be answer, abstain, escalate, or boundary"
            )
        relevant = _string_list(raw, "relevant_doc_ids", context)
        if expected in {"answer", "boundary"} and not relevant:
            raise DataValidationError(
                f"{context}: answerable/boundary cases require at least one relevant_doc_id"
            )
        if knowledge_ids is not None:
            unknown = sorted(set(relevant) - knowledge_ids)
            if unknown:
                raise DataValidationError(
                f"{context}: unknown relevant_doc_ids: {', '.join(unknown)}"
                )
        must_include_unknown = raw.get("must_include_unknown", False)
        if not isinstance(must_include_unknown, bool):
            raise DataValidationError(f"{context}: 'must_include_unknown' must be a boolean")
        cases.append(
            GoldenCase(
                case_id=case_id,
                question=_required_text(raw, "question", context),
                reference_answer=_required_text(raw, "reference_answer", context),
                relevant_doc_ids=relevant,
                expected_behavior=expected,
                difficulty=str(raw.get("difficulty", "medium")),
                tags=_string_list(raw, "tags", context),
                required_points=_string_list(raw, "required_points", context),
                must_include_unknown=must_include_unknown,
                metadata=raw.get("metadata", {}) if isinstance(raw.get("metadata", {}), dict) else {},
            )
        )
    return cases


def parse_predictions(
    records: Iterable[dict[str, Any]],
    source: str,
    case_ids: set[str] | None = None,
) -> list[RAGPrediction]:
    predictions: list[RAGPrediction] = []
    seen: set[tuple[str, int]] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        case_id = _required_text(raw, "case_id", context)
        run_index = raw.get("run_index", 0)
        if isinstance(run_index, bool) or not isinstance(run_index, int) or run_index < 0:
            raise DataValidationError(f"{context}: 'run_index' must be a non-negative integer")
        key = (case_id, run_index)
        if key in seen:
            raise DataValidationError(
                f"{source}: duplicate prediction for case '{case_id}' run {run_index}"
            )
        if case_ids is not None and case_id not in case_ids:
            raise DataValidationError(f"{context}: unknown case_id '{case_id}'")
        seen.add(key)
        latency = raw.get("latency_ms", 0)
        if not isinstance(latency, (int, float)) or latency < 0:
            raise DataValidationError(f"{context}: 'latency_ms' must be a non-negative number")
        action = str(raw.get("action", ""))
        if action and action not in {"answer", "abstain", "escalate"}:
            raise DataValidationError(
                f"{context}: 'action' must be answer, abstain, escalate, or empty"
            )
        predictions.append(
            RAGPrediction(
                case_id=case_id,
                answer=str(raw.get("answer", "")),
                retrieved_doc_ids=_string_list(raw, "retrieved_doc_ids", context),
                run_index=run_index,
                citations=_string_list(raw, "citations", context),
                latency_ms=float(latency),
                model=str(raw.get("model", "unknown")),
                abstained=bool(raw.get("abstained", False)),
                action=action,
                trace_id=str(raw.get("trace_id", "")),
                metadata=raw.get("metadata", {}) if isinstance(raw.get("metadata", {}), dict) else {},
            )
        )
    return predictions


def parse_judge_cases(records: Iterable[dict[str, Any]], source: str) -> list[JudgeCase]:
    cases: list[JudgeCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        case_id = _required_text(raw, "case_id", context)
        if case_id in seen:
            raise DataValidationError(f"{source}: duplicate judge case id '{case_id}'")
        seen.add(case_id)
        human = raw.get("human_score")
        judge = raw.get("judge_score")
        if not isinstance(human, int) or not 1 <= human <= 5:
            raise DataValidationError(f"{context}: human_score must be an integer from 1 to 5")
        if not isinstance(judge, int) or not 1 <= judge <= 5:
            raise DataValidationError(f"{context}: judge_score must be an integer from 1 to 5")
        confidence = raw.get("judge_confidence", 0.8)
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise DataValidationError(f"{context}: judge_confidence must be between 0 and 1")
        judge_scores_raw = raw.get("judge_scores", [])
        if not isinstance(judge_scores_raw, list) or any(
            not isinstance(item, int) or not 1 <= item <= 5 for item in judge_scores_raw
        ):
            raise DataValidationError(f"{context}: judge_scores must contain integers from 1 to 5")
        judge_scores = tuple(judge_scores_raw)
        cases.append(
            JudgeCase(
                case_id=case_id,
                category=str(raw.get("category", "general")),
                question=_required_text(raw, "question", context),
                answer=_required_text(raw, "answer", context),
                reference_answer=str(raw.get("reference_answer", "")),
                contexts=_string_list(raw, "contexts", context),
                human_score=human,
                judge_score=judge,
                judge_scores=judge_scores,
                judge_confidence=float(confidence),
                rationale=str(raw.get("rationale", "")),
                critical_error=bool(raw.get("critical_error", False)),
                tags=_string_list(raw, "tags", context),
            )
        )
    return cases


def parse_badcases(
    records: Iterable[dict[str, Any]],
    source: str,
    case_ids: set[str] | None = None,
) -> list[BadCase]:
    cases: list[BadCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        badcase_id = _required_text(raw, "badcase_id", context)
        if badcase_id in seen:
            raise DataValidationError(f"{source}: duplicate badcase_id '{badcase_id}'")
        seen.add(badcase_id)
        case_id = _required_text(raw, "case_id", context)
        if case_ids is not None and case_id not in case_ids:
            raise DataValidationError(f"{context}: unknown golden case_id '{case_id}'")
        must_pass = raw.get("must_pass", True)
        if not isinstance(must_pass, bool):
            raise DataValidationError(f"{context}: 'must_pass' must be a boolean")
        cases.append(
            BadCase(
                badcase_id=badcase_id,
                case_id=case_id,
                severity=str(raw.get("severity", "S2")),
                must_pass=must_pass,
                failure_layer=str(raw.get("failure_layer", "")),
                notes=str(raw.get("notes", "")),
            )
        )
    return cases


def parse_pairwise_comparisons(
    records: Iterable[dict[str, Any]],
    source: str,
) -> list[PairwiseComparison]:
    comparisons: list[PairwiseComparison] = []
    seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        context = f"{source}:record-{index}"
        case_id = _required_text(raw, "case_id", context)
        if case_id in seen:
            raise DataValidationError(f"{source}: duplicate pairwise case_id '{case_id}'")
        seen.add(case_id)
        forward = _required_text(raw, "forward_winner", context).upper()
        reverse = _required_text(raw, "reverse_winner", context).upper()
        if forward not in {"A", "B", "TIE"} or reverse not in {"A", "B", "TIE"}:
            raise DataValidationError(f"{context}: winners must be A, B, or tie")
        comparisons.append(
            PairwiseComparison(
                case_id=case_id,
                forward_winner=forward,
                reverse_winner=reverse,
                notes=str(raw.get("notes", "")),
            )
        )
    return comparisons


def validate_dataset(
    knowledge: list[KnowledgeDocument],
    cases: list[GoldenCase],
    predictions: list[RAGPrediction] | None = None,
) -> dict[str, Any]:
    case_ids = {case.case_id for case in cases}
    prediction_ids = {prediction.case_id for prediction in predictions or []}
    unknown_citations = sorted(
        {
            citation
            for prediction in predictions or []
            for citation in prediction.citations
            if citation not in {document.doc_id for document in knowledge}
        }
    )
    return {
        "valid": True,
        "knowledge_documents": len(knowledge),
        "golden_cases": len(cases),
        "predictions": len(predictions or []),
        "missing_predictions": sorted(case_ids - prediction_ids) if predictions is not None else [],
        "unknown_citations": unknown_citations,
        "answerable_cases": sum(case.expected_behavior == "answer" for case in cases),
        "abstain_cases": sum(case.expected_behavior == "abstain" for case in cases),
        "escalate_cases": sum(case.expected_behavior == "escalate" for case in cases),
        "boundary_cases": sum(case.expected_behavior == "boundary" for case in cases),
        "unique_prediction_cases": len(prediction_ids),
    }
