from __future__ import annotations

import unittest

from cseval.data import (
    DataValidationError,
    load_jsonl,
    parse_golden_cases,
    parse_knowledge_documents,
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
        self.assertEqual(len(cases), 25)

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


if __name__ == "__main__":
    unittest.main()
