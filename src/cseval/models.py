from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ExpectedBehavior = Literal["answer", "abstain", "escalate", "boundary"]


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    content: str
    category: str
    version: str = "1.0"
    updated_at: str = ""


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    question: str
    reference_answer: str
    relevant_doc_ids: tuple[str, ...]
    expected_behavior: ExpectedBehavior = "answer"
    difficulty: str = "medium"
    tags: tuple[str, ...] = ()
    required_points: tuple[str, ...] = ()
    must_include_unknown: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RAGPrediction:
    case_id: str
    answer: str
    retrieved_doc_ids: tuple[str, ...]
    run_index: int = 0
    citations: tuple[str, ...] = ()
    latency_ms: float = 0.0
    model: str = "unknown"
    abstained: bool = False
    action: str = ""
    trace_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeCase:
    case_id: str
    category: str
    question: str
    answer: str
    reference_answer: str
    contexts: tuple[str, ...]
    human_score: int
    judge_score: int
    judge_scores: tuple[int, ...] = ()
    judge_confidence: float = 0.8
    rationale: str = ""
    critical_error: bool = False
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedDocument:
    doc_id: str
    title: str
    content: str
    score: float


@dataclass(frozen=True)
class BadCase:
    badcase_id: str
    case_id: str
    severity: str = "S2"
    must_pass: bool = True
    failure_layer: str = ""
    notes: str = ""


@dataclass(frozen=True)
class PairwiseComparison:
    case_id: str
    forward_winner: str
    reverse_winner: str
    notes: str = ""
