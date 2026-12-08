from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calibration import calibrate_judge
from .data import (
    DataValidationError,
    load_jsonl,
    parse_golden_cases,
    parse_judge_cases,
    parse_knowledge_documents,
    parse_predictions,
    read_json,
    validate_dataset,
    write_json,
    write_jsonl,
)
from .judge import build_judge_prompt
from .rag import compare_rag_runs, evaluate_rag, run_extractive_rag
from .report import write_reports

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB = ROOT / "data/knowledge_base/ecommerce_policy.jsonl"
DEFAULT_GOLDEN = ROOT / "data/golden/qa_golden.jsonl"
DEFAULT_JUDGE = ROOT / "data/judge/labeled_cases.jsonl"
DEFAULT_CONFIG = ROOT / "configs/evaluation.json"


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
        predictions = run_extractive_rag(
            cases,
            knowledge,
            top_k=args.top_k or int(config.get("top_k", 5)),
            min_retrieval_score=float(config.get("retrieval_score_floor", 1.1)),
        )
    result = evaluate_rag(
        knowledge,
        cases,
        predictions,
        top_k=args.top_k or int(config.get("top_k", 5)),
        thresholds=config.get("quality_gates", {}),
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
    result = calibrate_judge(
        cases,
        pass_threshold=args.pass_threshold or int(config.get("judge_pass_threshold", 4)),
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
    predictions = run_extractive_rag(
        cases,
        knowledge,
        top_k=top_k,
        min_retrieval_score=float(config.get("retrieval_score_floor", 1.1)),
    )
    rag_result = evaluate_rag(
        knowledge,
        cases,
        predictions,
        top_k=top_k,
        thresholds=config.get("quality_gates", {}),
    )
    judge_cases = parse_judge_cases(load_jsonl(args.judge_cases), str(args.judge_cases))
    calibration = calibrate_judge(
        judge_cases,
        pass_threshold=int(config.get("judge_pass_threshold", 4)),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        output_dir / "rag_predictions.jsonl",
        [
            {
                "case_id": item.case_id,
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
        },
    )
    summary = {
        "rag": {
            "cases": rag_result["cases"],
            "hit_at_k": rag_result["summary"]["retrieval_hit_at_k"],
            "quality_gate_status": rag_result["quality_gate_status"],
            "quality_gate_score": rag_result["quality_gate_score"],
        },
        "judge": {
            "cases": calibration["baseline"]["cases"],
            "quadratic_weighted_kappa": calibration["baseline"][
                "quadratic_weighted_kappa"
            ],
            "ece": calibration["baseline"]["ece"],
            "status": calibration["calibration_status"],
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
    write_json(args.output, comparison)
    print(
        f"Paired comparison: {comparison['cases']} cases, "
        f"Answer F1 delta={comparison['paired_bootstrap']['answer_token_f1']['delta']:+.3f}"
    )
    print(f"Artifact: {Path(args.output).resolve()}")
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
    rag_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    rag_parser.add_argument("--output", default="reports/local/rag_evaluation.json")
    rag_parser.set_defaults(func=command_rag)

    calibrate_parser = subparsers.add_parser("calibrate", help="运行 Judge 一致性校准")
    calibrate_parser.add_argument("--input", default=str(DEFAULT_JUDGE))
    calibrate_parser.add_argument("--pass-threshold", type=int)
    calibrate_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    calibrate_parser.add_argument(
        "--output",
        default="reports/local/judge_calibration.json",
    )
    calibrate_parser.set_defaults(func=command_calibrate)

    demo_parser = subparsers.add_parser("demo", help="生成完整离线评测报告交付物")
    demo_parser.add_argument("--kb", default=str(DEFAULT_KB))
    demo_parser.add_argument("--cases", default=str(DEFAULT_GOLDEN))
    demo_parser.add_argument("--judge-cases", default=str(DEFAULT_JUDGE))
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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = args.func(args)
    except (DataValidationError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(exit_code)
