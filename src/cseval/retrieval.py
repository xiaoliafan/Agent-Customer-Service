from __future__ import annotations

import math
from collections import Counter

from .models import KnowledgeDocument, RetrievedDocument
from .text import tokenize


class BM25Retriever:
    """Small deterministic BM25 index suitable for offline demos and CI smoke tests."""

    def __init__(
        self,
        documents: list[KnowledgeDocument],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not documents:
            raise ValueError("BM25Retriever requires at least one document")
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._tokens = [
            tokenize(f"{document.title} {document.category} {document.content}")
            for document in documents
        ]
        self._term_frequencies = [Counter(tokens) for tokens in self._tokens]
        self._document_frequencies: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            self._document_frequencies.update(frequencies.keys())
        self._average_length = sum(map(len, self._tokens)) / len(self._tokens)

    def _idf(self, term: str) -> float:
        document_frequency = self._document_frequencies.get(term, 0)
        total = len(self.documents)
        return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        query_terms = tokenize(query)
        if not query_terms or top_k <= 0:
            return []
        scores: list[float] = []
        for frequencies, tokens in zip(self._term_frequencies, self._tokens):
            length = len(tokens)
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / max(self._average_length, 1)
                )
                score += self._idf(term) * frequency * (self.k1 + 1) / denominator
            scores.append(score)
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        return [
            RetrievedDocument(
                doc_id=self.documents[index].doc_id,
                title=self.documents[index].title,
                content=self.documents[index].content,
                score=score,
            )
            for index, score in ranked[:top_k]
            if score > 0
        ]

