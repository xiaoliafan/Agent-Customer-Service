from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .adapters.deepeval_adapter import (
    DeepEvalConfigurationError,
    DeepEvalRunner,
    JsonResultCache,
    calibrate_deepeval_results,
    evaluate_deepeval_cases,
    load_pilot_config,
    prepare_adapter_cases,
)
from .calibration import calibrate_judge
from .data import (
    DataValidationError,
    load_jsonl,
    parse_badcases,
    parse_golden_cases,
    parse_judge_cases,
    parse_knowledge_documents,
    parse_pairwise_comparisons,
    parse_predictions,
    read_json,
    sha256_file,
    sha256_text,
    validate_dataset,
    write_json,
    write_jsonl,
)
from .judge import RUBRIC, build_judge_prompt
from .rag import (
    apply_badcase_regression,
    compare_rag_runs,
    evaluate_rag,
    run_extractive_rag,
)
from .report import write_reports

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB = ROOT / "data/knowledge_base/ecommerce_policy.jsonl"
DEFAULT_GOLDEN = ROOT / "data/golden/qa_golden.jsonl"
DEFAULT_JUDGE = ROOT / "data/judge/labeled_cases.jsonl"
DEFAULT_BADGES = ROOT / "data/badcases/regression_badcases.jsonl"
DEFAULT_POSITION_BIAS = ROOT / "data/judge/position_bias.jsonl"
DEFAULT_DEEPEVAL_CONFIG = ROOT / "configs/deepeval_pilot.json"
DEFAULT_CONFIG = ROOT / "configs/evaluation.json"


def _load_env_file(path: str | Path = ROOT / ".env") -> None:
    target = Path(path)
    if not target.exists():
        return
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and value:
            os.environ.setdefault(key, value)


def _load_config(path: str | Path | None) -> dict:
    target = Path(path) if path else DEFAULT_CONFIG
    return read_json(target) if target.exists() else {}


def _load_rag_inputs(args: argparse.Namespace):
    knowledge_records = load_jsonl(args.kb)
    knowledge = parse_knowledge_documents(knowledge_records, str(args.kb))
    knowledge_ids = {document.doc_id for document in knowledge}
    cases = parse_golden_cases(
        load_jsonl(args.cases),
        str(args.cases),
        knowledge_ids=knowledge_ids,
    )
    return knowledge, cases


def _load_optional_records(path: str | Path | None) -> list[dict]:
    if not path:
        return []
    target = Path(path)
    return load_jsonl(target) if target.exists() else []


def _load_badcases(path: str | Path | None, case_ids: set[str]):
    records = _load_optional_records(path)
    return parse_badcases(records, str(path), case_ids=case_ids) if records else []


def _load_position_bias(path: str | Path | None):
    records = _load_optional_records(path)
    return parse_pairwise_comparisons(records, str(path)) if records else []


def _file_fingerprint(path: str | Path | None) -> dict[str, str] | None:
    if not path or not Path(path).exists():
        return None
    target = Path(path)
    return {"path": str(target.resolve()), "sha256": sha256_file(target)}


def _build_provenance(
    *,
    kb: str | Path,
    cases: str | Path,
    config: str | Path | None,
    predictions: str | Path | None = None,
    judge_cases: str | Path | None = None,
    badcases: str | Path | None = None,
    position_bias: str | Path | None = None,
) -> dict:
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in sorted((ROOT / "src/cseval").rglob("*.py"))
    }
    return {
        "schema_version": "1.0",
        "files": {
            "knowledge_base": _file_fingerprint(kb),
            "golden_cases": _file_fingerprint(cases),
            "config": _file_fingerprint(config),
            "predictions": _file_fingerprint(predictions),
            "judge_cases": _file_fingerprint(judge_cases),
            "badcases": _file_fingerprint(badcases),
            "position_bias": _file_fingerprint(position_bias),
        },
        "judge_rubric_sha256": sha256_text(RUBRIC),
        "source_hashes": source_hashes,
        "source_tree_sha256": sha256_text(
            json.dumps(source_hashes, ensure_ascii=False, sort_keys=True)
        ),
    }


def command_validate(args: argparse.Namespace) -> int:
    knowledge, cases = _load_rag_inputs(args)
    predictions = None
    if args.predictions:
        predictions = parse_predictions(
            load_jsonl(args.predictions),
            str(args.predictions),
            case_ids={case.case_id for case in cases},
        )
    summary = validate_dataset(knowledge, cases, predictions)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def command_rag(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    knowledge, cases = _load_rag_inputs(args)
    if args.predictions:
        predictions = parse_predictions(
            load_jsonl(args.predictions),
            str(args.predictions),
            case_ids={case.case_id for case in cases},
        )
    else:
        repeats = args.repeats or int(config.get("repeats", 1))
        predictions = run_extractive_rag(
            cases,
            knowledge,
            top_k=args.top_k or int(config.get("top_k", 5)),
            min_retrieval_score=float(config.get("retrieval_score_floor", 1.1)),
            repeats=repeats,
        )
    result = evaluate_rag(
        knowledge,
        cases,
        predictions,
        top_k=args.top_k or int(config.get("top_k", 5)),
        thresholds=config.get("quality_gates", {}),
    )
    badcases = _load_badcases(
        getattr(args, "badcases", None),
        {case.case_id for case in cases},
    )
    apply_badcase_regression(result, badcases)
    result["provenance"] = _build_provenance(
        kb=args.kb,
        cases=args.cases,
        config=args.config,
        predictions=getattr(args, "predictions", None),
        badcases=getattr(args, "badcases", None),
    )
    output = Path(args.output)
    write_json(output, result)
    print(
        f"RAG evaluation: {result['cases']} cases, "
        f"Hit@K={result['summary']['retrieval_hit_at_k']:.3f}, "
        f"gate={result['quality_gate_status']}"
    )
    print(f"Artifact: {output.resolve()}")
    return 0


def command_calibrate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    cases = parse_judge_cases(load_jsonl(args.input), str(args.input))
    position_bias = _load_position_bias(getattr(args, "position_bias", None))
    result = calibrate_judge(
        cases,
        pass_threshold=args.pass_threshold or int(config.get("judge_pass_threshold", 4)),
        position_bias=position_bias,
    )
    result["provenance"] = _build_provenance(
        kb=DEFAULT_KB,
        cases=DEFAULT_GOLDEN,
        config=args.config,
        judge_cases=args.input,
        position_bias=getattr(args, "position_bias", None),
    )
    write_json(args.output, result)
    print(
        f"Judge calibration: QWK={result['baseline']['quadratic_weighted_kappa']:.3f}, "
        f"ECE={result['baseline']['ece']:.3f}, status={result['calibration_status']}"
    )
    print(f"Artifact: {Path(args.output).resolve()}")
    return 0


def command_demo(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    knowledge = parse_knowledge_documents(load_jsonl(args.kb), str(args.kb))
    knowledge_ids = {document.doc_id for document in knowledge}
    cases = parse_golden_cases(load_jsonl(args.cases), str(args.cases), knowledge_ids)
    top_k = int(config.get("top_k", 5))
    repeats = int(config.get("repeats", 1))
    predictions = run_extractive_rag(
        cases,
        knowledge,
        top_k=top_k,
        min_retrieval_score=float(config.get("retrieval_score_floor", 1.1)),
        repeats=repeats,
    )
    rag_result = evaluate_rag(
        knowledge,
        cases,
        predictions,
        top_k=top_k,
        thresholds=config.get("quality_gates", {}),
    )
    badcases = _load_badcases(args.badcases, {case.case_id for case in cases})
    apply_badcase_regression(rag_result, badcases)
    judge_cases = parse_judge_cases(load_jsonl(args.judge_cases), str(args.judge_cases))
    position_bias = _load_position_bias(args.position_bias)
    calibration = calibrate_judge(
        judge_cases,
        pass_threshold=int(config.get("judge_pass_threshold", 4)),
        position_bias=position_bias,
    )
    provenance = _build_provenance(
        kb=args.kb,
        cases=args.cases,
        config=args.config,
        judge_cases=args.judge_cases,
        badcases=args.badcases,
        position_bias=args.position_bias,
    )
    rag_result["provenance"] = provenance
    calibration["provenance"] = provenance
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        output_dir / "rag_predictions.jsonl",
        [
            {
                "case_id": item.case_id,
                "run_index": item.run_index,
                "answer": item.answer,
                "retrieved_doc_ids": list(item.retrieved_doc_ids),
                "citations": list(item.citations),
                "latency_ms": item.latency_ms,
                "model": item.model,
                "abstained": item.abstained,
                "action": item.action,
                "trace_id": item.trace_id,
                "metadata": item.metadata,
            }
            for item in predictions
        ],
    )
    (output_dir / "judge_prompt_preview.md").write_text(
        build_judge_prompt(judge_cases[0]) + "\n",
        encoding="utf-8",
    )
    artifacts = write_reports(
        rag_result,
        calibration,
        output_dir,
        run_metadata={
            "model": predictions[0].model if predictions else "extractive-bm25-v1",
            "dataset": str(Path(args.cases).resolve()),
            "knowledge_base": str(Path(args.kb).resolve()),
            "judge_dataset": str(Path(args.judge_cases).resolve()),
            "top_k": top_k,
            "repeats": repeats,
            "provenance": provenance,
        },
    )
    summary = {
        "rag": {
            "cases": rag_result["cases"],
            "hit_at_k": rag_result["summary"]["retrieval_hit_at_k"],
            "case_pass_rate": rag_result["summary"]["case_pass_rate"],
            "flaky_rate": rag_result["run_summary"]["flaky_rate"],
            "badcase_status": rag_result.get("badcase_regression", {}).get("status", "not_run"),
            "quality_gate_status": rag_result["quality_gate_status"],
            "quality_gate_score": rag_result["quality_gate_score"],
        },
        "judge": {
            "cases": calibration["baseline"]["cases"],
            "quadratic_weighted_kappa": calibration["baseline"][
                "quadratic_weighted_kappa"
            ],
            "ece": calibration["baseline"]["ece"],
            "position_bias_rate": calibration["position_bias"]["position_bias_rate"],
            "judge_flaky_rate": calibration["stability"]["flaky_rate"],
            "bias_status": calibration["bias_diagnostics"]["status"],
            "status": calibration["calibration_status"],
        },
        "provenance": {
            "source_tree_sha256": provenance["source_tree_sha256"],
            "judge_rubric_sha256": provenance["judge_rubric_sha256"],
        },
        "artifacts": artifacts,
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def command_judge_prompt(args: argparse.Namespace) -> int:
    cases = parse_judge_cases(load_jsonl(args.input), str(args.input))
    selected = next((case for case in cases if case.case_id == args.case_id), None)
    if selected is None:
        raise DataValidationError(f"unknown judge case id: {args.case_id}")
    prompt = build_judge_prompt(selected)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(prompt + "\n", encoding="utf-8")
    print(f"Prompt artifact: {Path(args.output).resolve()}")
    return 0


def command_compare(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    knowledge, cases = _load_rag_inputs(args)
    case_ids = {case.case_id for case in cases}
    baseline_predictions = parse_predictions(
        load_jsonl(args.baseline_predictions),
        str(args.baseline_predictions),
        case_ids=case_ids,
    )
    candidate_predictions = parse_predictions(
        load_jsonl(args.candidate_predictions),
        str(args.candidate_predictions),
        case_ids=case_ids,
    )
    top_k = args.top_k or int(config.get("top_k", 5))
    thresholds = config.get("quality_gates", {})
    baseline = evaluate_rag(
        knowledge,
        cases,
        baseline_predictions,
        top_k=top_k,
        thresholds=thresholds,
    )
    candidate = evaluate_rag(
        knowledge,
        cases,
        candidate_predictions,
        top_k=top_k,
        thresholds=thresholds,
    )
    comparison = compare_rag_runs(baseline, candidate)
    comparison["baseline_model"] = baseline_predictions[0].model if baseline_predictions else ""
    comparison["candidate_model"] = (
        candidate_predictions[0].model if candidate_predictions else ""
    )
    comparison["baseline_quality_gate_status"] = baseline["quality_gate_status"]
    comparison["candidate_quality_gate_status"] = candidate["quality_gate_status"]
    comparison["provenance"] = _build_provenance(
        kb=args.kb,
        cases=args.cases,
        config=args.config,
        predictions=None,
    )
    comparison["provenance"]["files"]["baseline_predictions"] = _file_fingerprint(
        args.baseline_predictions
    )
    comparison["provenance"]["files"]["candidate_predictions"] = _file_fingerprint(
        args.candidate_predictions
    )
    write_json(args.output, comparison)
    print(
        f"Paired comparison: {comparison['cases']} cases, "
        f"case-pass delta={comparison['case_pass']['delta']:+.3f}, "
        f"McNemar p={comparison['case_pass']['mcnemar_exact_p']:.3f}"
    )
    print(f"Artifact: {Path(args.output).resolve()}")
    return 0


def command_deepeval(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    knowledge, cases = _load_rag_inputs(args)
    if args.predictions:
        predictions = parse_predictions(
            load_jsonl(args.predictions),
            str(args.predictions),
            case_ids={case.case_id for case in cases},
        )
    else:
        predictions = run_extractive_rag(
            cases,
            knowledge,
            top_k=int(config.get("top_k", 5)),
            min_retrieval_score=float(config.get("retrieval_score_floor", 1.1)),
        )
    case_ids, metrics, pilot_config = load_pilot_config(args.pilot_config)
    case_ids = case_ids[: args.max_cases]
    adapter_cases = prepare_adapter_cases(
        knowledge,
        cases,
        predictions,
        case_ids,
        run_index=args.run_index,
    )
    provenance = _build_provenance(
        kb=args.kb,
        cases=args.cases,
        config=args.config,
        predictions=args.predictions,
    )
    provenance["files"]["deepeval_pilot_config"] = _file_fingerprint(args.pilot_config)
    provenance["files"]["deepeval_labels"] = _file_fingerprint(args.labels)

    if args.dry_run:
        result = {
            "schema_version": "1.0",
            "evaluation": "deepeval_pilot_dry_run",
            "cases": len(adapter_cases),
            "metric_runs": len(adapter_cases) * len(metrics),
            "metrics": [spec.cache_payload() for spec in metrics],
            "prepared_cases": [case.cache_payload() for case in adapter_cases],
            "provenance": provenance,
        }
    else:
        api_key = os.getenv(args.api_key_env) or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise DeepEvalConfigurationError(
                f"set {args.api_key_env} or OPENAI_API_KEY before running DeepEval"
            )
        model_name = (
            args.model
            or os.getenv("DEEPEVAL_MODEL")
            or str(pilot_config.get("model", ""))
            or "gpt-4o-mini"
        )
        base_url = args.base_url or os.getenv("DEEPEVAL_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        runner = DeepEvalRunner(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        cache = JsonResultCache(args.cache, enabled=not args.no_cache)
        result = evaluate_deepeval_cases(adapter_cases, metrics, runner, cache=cache)
        cache.save()
        labels = _load_optional_records(args.labels)
        if labels:
            result["calibration"] = calibrate_deepeval_results(result, labels)
        result["provenance"] = provenance
    output = Path(args.output)
    write_json(output, result)
    if args.dry_run:
        print(f"DeepEval dry run: {len(adapter_cases)} cases, {len(metrics)} metrics")
    else:
        print(
            f"DeepEval pilot: {result['cases']} cases, "
            f"model={result['model']}, version={result['deepeval_version']}"
        )
    print(f"Artifact: {output.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cseval",
        description="电商客服 RAG 与 LLM Judge 评测工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="校验数据契约和引用")
    validate_parser.add_argument("--kb", default=str(DEFAULT_KB))
    validate_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    validate_parser.add_argument("--predictions")
    validate_parser.set_defaults(func=command_validate)

    rag_parser = subparsers.add_parser("rag", help="运行 RAG 评测")
    rag_parser.add_argument("--kb", default=str(DEFAULT_KB))
    rag_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    rag_parser.add_argument("--predictions", help="可选；缺省时运行离线 BM25 基线")
    rag_parser.add_argument("--top-k", type=int)
    rag_parser.add_argument("--repeats", type=int)
    rag_parser.add_argument("--badcases", default=str(DEFAULT_BADGES))
    rag_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    rag_parser.add_argument("--output", default="reports/local/rag_evaluation.json")
    rag_parser.set_defaults(func=command_rag)

    calibrate_parser = subparsers.add_parser("calibrate", help="运行 Judge 一致性校准")
    calibrate_parser.add_argument("--input", default=str(DEFAULT_JUDGE))
    calibrate_parser.add_argument("--pass-threshold", type=int)
    calibrate_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    calibrate_parser.add_argument("--position-bias", default=str(DEFAULT_POSITION_BIAS))
    calibrate_parser.add_argument(
        "--output",
        default="reports/local/judge_calibration.json",
    )
    calibrate_parser.set_defaults(func=command_calibrate)

    demo_parser = subparsers.add_parser("demo", help="生成完整离线评测报告交付物")
    demo_parser.add_argument("--kb", default=str(DEFAULT_KB))
    demo_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    demo_parser.add_argument("--judge-cases", default=str(DEFAULT_JUDGE))
    demo_parser.add_argument("--badcases", default=str(DEFAULT_BADGES))
    demo_parser.add_argument("--position-bias", default=str(DEFAULT_POSITION_BIAS))
    demo_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    demo_parser.add_argument("--output-dir", default="reports/demo")
    demo_parser.set_defaults(func=command_demo)

    prompt_parser = subparsers.add_parser("judge-prompt", help="导出指定样本的 Judge Prompt")
    prompt_parser.add_argument("--input", default=str(DEFAULT_JUDGE))
    prompt_parser.add_argument("--case-id", required=True)
    prompt_parser.add_argument("--output", default="reports/local/judge_prompt.md")
    prompt_parser.set_defaults(func=command_judge_prompt)

    compare_parser = subparsers.add_parser(
        "compare",
        help="使用配对 bootstrap 比较两个 RAG 版本",
    )
    compare_parser.add_argument("--kb", default=str(DEFAULT_KB))
    compare_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    compare_parser.add_argument("--baseline-predictions", required=True)
    compare_parser.add_argument("--candidate-predictions", required=True)
    compare_parser.add_argument("--top-k", type=int)
    compare_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    compare_parser.add_argument(
        "--output",
        default="reports/local/rag_comparison.json",
    )
    compare_parser.set_defaults(func=command_compare)

    deepeval_parser = subparsers.add_parser(
        "deepeval",
        help="运行可选 DeepEval 语义评测；默认不会被 test/demo 调用",
    )
    deepeval_parser.add_argument("--kb", default=str(DEFAULT_KB))
    deepeval_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    deepeval_parser.add_argument("--predictions")
    deepeval_parser.add_argument("--pilot-config", default=str(DEFAULT_DEEPEVAL_CONFIG))
    deepeval_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    deepeval_parser.add_argument("--labels")
    deepeval_parser.add_argument("--model")
    deepeval_parser.add_argument("--base-url")
    deepeval_parser.add_argument("--api-key-env", default="DEEPEVAL_API_KEY")
    deepeval_parser.add_argument("--temperature", type=float, default=0.0)
    deepeval_parser.add_argument("--max-tokens", type=int, default=800)
    deepeval_parser.add_argument("--max-cases", type=int, default=10)
    deepeval_parser.add_argument("--run-index", type=int, default=0)
    deepeval_parser.add_argument(
        "--cache",
        default="reports/local/deepeval_cache.json",
    )
    deepeval_parser.add_argument("--no-cache", action="store_true")
    deepeval_parser.add_argument("--dry-run", action="store_true")
    deepeval_parser.add_argument(
        "--output",
        default="reports/local/deepeval_pilot.json",
    )
    deepeval_parser.set_defaults(func=command_deepeval)
    return parser


def main() -> None:
    _load_env_file()
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = args.func(args)
    except (DataValidationError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(exit_code)
