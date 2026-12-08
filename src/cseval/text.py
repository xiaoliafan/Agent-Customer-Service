from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    tokens: list[str] = []
    for chunk in _TOKEN_RE.findall(normalized):
        if "\u4e00" <= chunk[0] <= "\u9fff":
            if len(chunk) == 1:
                tokens.append(chunk)
            else:
                tokens.extend(chunk[index : index + 2] for index in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
    return tokens


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred or not ref:
        return float(pred == ref)
    previous = [0] * (len(ref) + 1)
    for pred_token in pred:
        current = [0]
        for index, ref_token in enumerate(ref, start=1):
            if pred_token == ref_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def lexical_support(sentence: str, contexts: list[str]) -> float:
    sentence_tokens = set(tokenize(sentence))
    if not sentence_tokens:
        return 0.0
    context_tokens = set(tokenize(" ".join(contexts)))
    return len(sentence_tokens & context_tokens) / len(sentence_tokens)


def answer_grounding(answer: str, contexts: list[str], threshold: float = 0.35) -> dict[str, float]:
    sentences = split_sentences(answer)
    if not sentences or not contexts:
        return {"grounding": 0.0, "unsupported_claim_rate": float(bool(sentences))}
    supports = [lexical_support(sentence, contexts) for sentence in sentences]
    unsupported = sum(score < threshold for score in supports)
    return {
        "grounding": sum(supports) / len(supports),
        "unsupported_claim_rate": unsupported / len(supports),
    }


def answer_relevance(question: str, answer: str) -> float:
    question_tokens = set(tokenize(question))
    answer_tokens = set(tokenize(answer))
    if not question_tokens or not answer_tokens:
        return 0.0
    return len(question_tokens & answer_tokens) / math.sqrt(len(question_tokens) * len(answer_tokens))


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
