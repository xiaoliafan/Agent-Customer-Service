from __future__ import annotations

import unittest

from cseval.data import load_jsonl, parse_golden_cases, parse_knowledge_documents
from cseval.rag import compare_rag_runs, evaluate_rag, run_extractive_rag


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
        self.assertEqual(result["cases"], 25)
        self.assertGreaterEqual(result["summary"]["retrieval_hit_at_k"], 0.85)
        self.assertIn("quality_gates", result)
        self.assertEqual(len(result["case_results"]), 25)

    def test_unanswerable_case_prefers_abstention(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        rows = {row["case_id"]: row for row in result["case_results"]}
        self.assertTrue(rows["cs-021"]["abstained"])
        self.assertTrue(rows["cs-023"]["abstained"])

    def test_identical_run_has_zero_paired_delta(self) -> None:
        result = evaluate_rag(self.knowledge, self.cases, self.predictions, top_k=5)
        comparison = compare_rag_runs(result, result)
        self.assertEqual(comparison["cases"], 25)
        self.assertEqual(comparison["paired_bootstrap"]["answer_token_f1"]["delta"], 0.0)
        self.assertFalse(comparison["regressed_case_ids"])


if __name__ == "__main__":
    unittest.main()
