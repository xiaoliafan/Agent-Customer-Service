from __future__ import annotations

import unittest

from cseval.data import (
    DataValidationError,
    load_jsonl,
    parse_badcases,
    parse_golden_cases,
    parse_knowledge_documents,
    parse_pairwise_comparisons,
    parse_predictions,
)


class DataContractTests(unittest.TestCase):
    def test_default_datasets_parse(self) -> None:
        knowledge = parse_knowledge_documents(
            load_jsonl("data/knowledge_base/ecommerce_policy.jsonl"),
            "knowledge",
        )
        cases = parse_golden_cases(
            load_jsonl("data/golden/qa_golden.jsonl"),
            "cases",
            {document.doc_id for document in knowledge},
        )
        self.assertEqual(len(knowledge), 20)
        self.assertEqual(len(cases), 26)
        self.assertEqual(
            next(case for case in cases if case.case_id == "cs-026").expected_behavior,
            "boundary",
        )

    def test_answerable_case_requires_evidence(self) -> None:
        with self.assertRaises(DataValidationError):
            parse_golden_cases(
                [
                    {
                        "id": "bad-1",
                        "question": "测试问题",
                        "reference_answer": "测试答案",
                        "relevant_doc_ids": [],
                        "expected_behavior": "answer",
                    }
                ],
                "inline",
            )

    def test_unknown_evidence_is_rejected(self) -> None:
        with self.assertRaises(DataValidationError):
            parse_golden_cases(
                [
                    {
                        "id": "bad-2",
                        "question": "测试问题",
                        "reference_answer": "测试答案",
                        "relevant_doc_ids": ["missing-doc"],
                        "expected_behavior": "answer",
                    }
                ],
                "inline",
                knowledge_ids={"known-doc"},
            )

    def test_repeated_predictions_use_unique_run_index(self) -> None:
        predictions = parse_predictions(
            [
                {
                    "case_id": "case-1",
                    "run_index": 0,
                    "answer": "a",
                    "retrieved_doc_ids": [],
                },
                {
                    "case_id": "case-1",
                    "run_index": 1,
                    "answer": "b",
                    "retrieved_doc_ids": [],
                },
            ],
            "inline",
            case_ids={"case-1"},
        )
        self.assertEqual([item.run_index for item in predictions], [0, 1])
        with self.assertRaises(DataValidationError):
            parse_predictions(
                [
                    {"case_id": "case-1", "run_index": 0, "answer": "a"},
                    {"case_id": "case-1", "run_index": 0, "answer": "b"},
                ],
                "inline",
                case_ids={"case-1"},
            )

    def test_badcase_and_pairwise_contracts(self) -> None:
        badcases = parse_badcases(
            [{"badcase_id": "bc-1", "case_id": "case-1", "severity": "S1"}],
            "inline",
            case_ids={"case-1"},
        )
        comparisons = parse_pairwise_comparisons(
            [{"case_id": "case-1", "forward_winner": "A", "reverse_winner": "B"}],
            "inline",
        )
        self.assertTrue(badcases[0].must_pass)
        self.assertEqual(comparisons[0].reverse_winner, "B")


if __name__ == "__main__":
    unittest.main()
