from __future__ import annotations

import unittest

from cseval.data import load_jsonl, parse_knowledge_documents
from cseval.metrics import retrieval_metrics
from cseval.retrieval import BM25Retriever


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = parse_knowledge_documents(
            load_jsonl("data/knowledge_base/ecommerce_policy.jsonl"),
            "knowledge",
        )
        cls.retriever = BM25Retriever(cls.documents)

    def test_refund_query_finds_refund_document(self) -> None:
        results = self.retriever.search("退款多久到账", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0].doc_id, "refund-time")

    def test_security_query_finds_security_document(self) -> None:
        results = self.retriever.search("有人索要短信验证码怎么办", top_k=3)
        self.assertTrue(results)
        self.assertIn("privacy-security", [item.doc_id for item in results])

    def test_retrieval_metric_ideal_ranking(self) -> None:
        metrics = retrieval_metrics(["a", "b"], ["a", "b", "c"], k=3)
        self.assertEqual(metrics["hit_at_k"], 1.0)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 1.0)
        self.assertAlmostEqual(metrics["ndcg_at_k"], 1.0)


if __name__ == "__main__":
    unittest.main()

