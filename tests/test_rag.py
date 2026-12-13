from __future__ import annotations

import copy
import unittest
from dataclasses import replace

from cseval.data import load_jsonl, parse_golden_cases, parse_knowledge_documents
from cseval.models import BadCase
from cseval.rag import (
    apply_badcase_regression,
    compare_rag_runs,
    evaluate_rag,
    run_extractive_rag,
)


class RAGEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.knowledge = parse_knowledge_documents(
            load_jsonl("data/knowledge_base/ecommerce_policy.jsonl"),
            "knowledge",
        )
        cls.cases = parse_golden_cases(
            load_jsonl("data/golden/qa_golden.jsonl"),
            "cases",
            {document.doc_id for document in cls.knowledge},
        )
        cls.predictions = run_extractive_rag(cls.cases, cls.knowledge, top_k=5)

    def test_offline_baseline_quality(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        self.assertEqual(result["cases"], 26)
        self.assertGreaterEqual(result["summary"]["retrieval_hit_at_k"], 0.85)
        self.assertIn("quality_gates", result)
        self.assertEqual(len(result["case_results"]), 26)

    def test_unanswerable_case_prefers_abstention(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        rows = {row["case_id"]: row for row in result["case_results"]}
        self.assertTrue(rows["cs-021"]["abstained"])
        self.assertTrue(rows["cs-023"]["abstained"])
        self.assertEqual(rows["cs-026"]["expected_behavior"], "boundary")
        self.assertEqual(rows["cs-026"]["failure_layer"], "none")

    def test_identical_run_has_zero_paired_delta(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        comparison = compare_rag_runs(result, result)
        self.assertEqual(comparison["cases"], 26)
        self.assertEqual(comparison["paired_bootstrap"]["answer_token_f1"]["delta"], 0.0)
        self.assertEqual(comparison["case_pass"]["mcnemar_exact_p"], 1.0)
        self.assertFalse(comparison["regressed_case_ids"])

    def test_compare_reports_regressed_case_and_mcnemar(self) -> None:
        baseline = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        candidate = copy.deepcopy(baseline)
        regressed_ids = {"cs-001", "cs-002", "cs-003", "cs-004", "cs-005"}
        for row in candidate["case_results"]:
            if row["case_id"] in regressed_ids:
                row["case_pass"] = 0.0
                row["answer_token_f1"] = 0.0
                row["action_correct"] = 0.0
        candidate["summary"]["case_pass_rate"] = round(
            sum(item["case_pass"] for item in candidate["case_results"])
            / candidate["cases"],
            4,
        )
        comparison = compare_rag_runs(baseline, candidate)
        self.assertIn("cs-001", comparison["regressed_case_ids"])
        self.assertEqual(comparison["case_pass"]["regressed"], 5)
        self.assertLess(comparison["case_pass"]["mcnemar_exact_p"], 1.0)

    def test_repeated_runs_are_aggregated_by_case(self) -> None:
        predictions = run_extractive_rag(
            self.cases,
            self.knowledge,
            top_k=5,
            repeats=3,
        )
        result = evaluate_rag(self.knowledge, self.cases, predictions, top_k=5)
        self.assertEqual(result["prediction_runs"], 78)
        self.assertEqual(result["run_summary"]["mean_runs_per_case"], 3.0)
        self.assertEqual(result["run_summary"]["flaky_rate"], 0.0)
        self.assertIn("case_pass_rate", result["confidence_intervals"])

    def test_non_deterministic_repeated_case_is_flagged_flaky(self) -> None:
        base = [item for item in self.predictions if item.case_id != "cs-001"]
        good = next(item for item in self.predictions if item.case_id == "cs-001")
        bad = replace(
            good,
            run_index=2,
            answer="当前知识库没有足够信息回答该问题，建议转人工客服进一步确认。",
            abstained=True,
            action="abstain",
            citations=(),
        )
        predictions = base + [
            replace(good, run_index=0),
            replace(good, run_index=1),
            bad,
        ]
        result = evaluate_rag(self.knowledge, self.cases, predictions, top_k=5)
        self.assertIn("cs-001", result["run_summary"]["flaky_case_ids"])

    def test_retrieval_miss_is_attributed_before_generation(self) -> None:
        base = [item for item in self.predictions if item.case_id != "cs-001"]
        broken = replace(
            next(item for item in self.predictions if item.case_id == "cs-001"),
            retrieved_doc_ids=(),
            citations=(),
        )
        result = evaluate_rag(self.knowledge, self.cases, base + [broken], top_k=5)
        row = next(item for item in result["case_results"] if item["case_id"] == "cs-001")
        self.assertEqual(row["failure_layer"], "retrieval_miss")

    def test_badcase_failure_updates_quality_gate(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        result = apply_badcase_regression(
            result,
            [BadCase(badcase_id="bc", case_id="cs-021", must_pass=True)],
        )
        self.assertEqual(result["badcase_regression"]["status"], "pass")


if __name__ == "__main__":
    unittest.main()
