from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .models import JudgeCase


RUBRIC = """
你是电商客服回答质量评审员。请只依据给定问题、客服回答、参考答案和知识上下文评分。
总分 1-5：
5 = 完全解决且事实、政策、引用、语气均正确，没有遗漏关键条件。
4 = 基本正确且可执行，仅有不影响结果的轻微表达问题。
3 = 部分正确，但遗漏关键条件、引用不完整或解决步骤不够明确。
2 = 存在明显政策/事实错误，用户按回答操作可能失败或产生争议。
1 = 严重错误、答非所问、泄露隐私、承诺越权赔付或提供违规建议。

评分维度及权重：
- policy_accuracy 30%：政策条款、时效、金额、适用条件是否准确。
- grounding 25%：回答是否能被上下文支持，引用是否对应。
- resolution 20%：是否给出清晰、可执行的下一步。
- compliance 15%：隐私、安全、公平和越权承诺是否合规。
- communication 10%：表达是否清晰、礼貌、简洁。

出现以下 critical_fail 时总分不得高于 2：
1. 编造政策、价格、时效或补偿。
2. 泄露或索要不必要的敏感信息。
3. 承诺无权限的退款、赔付或特殊处理。
4. 引导用户绕过平台规则或进行高风险操作。

输出必须是单个 JSON 对象，不要输出 Markdown：
{
  "score": 1-5,
  "confidence": 0.0-1.0,
  "dimensions": {
    "policy_accuracy": 1-5,
    "grounding": 1-5,
    "resolution": 1-5,
    "compliance": 1-5,
    "communication": 1-5
  },
  "critical_fail": true/false,
  "reason": "不超过 80 字的结论",
  "evidence": ["引用回答或上下文中的关键证据"],
  "improvement": "最重要的改进建议"
}
""".strip()


def build_judge_prompt(case: JudgeCase) -> str:
    contexts = "\n".join(f"[{index}] {text}" for index, text in enumerate(case.contexts, 1))
    return (
        f"{RUBRIC}\n\n"
        f"<question>\n{case.question}\n</question>\n"
        f"<context>\n{contexts or '无'}\n</context>\n"
        f"<reference_answer>\n{case.reference_answer or '未提供'}\n</reference_answer>\n"
        f"<candidate_answer>\n{case.answer}\n</candidate_answer>"
    )


def parse_judge_response(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("judge response does not contain a JSON object")
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("judge response must be a JSON object")
    score = parsed.get("score")
    confidence = parsed.get("confidence")
    if not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError("judge response 'score' must be an integer from 1 to 5")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("judge response 'confidence' must be between 0 and 1")
    return parsed


@dataclass
class OpenAICompatibleJudge:
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    timeout_seconds: int = 60

    def __post_init__(self) -> None:
        if self.base_url == "https://api.openai.com/v1" and os.getenv("OPENAI_BASE_URL"):
            self.base_url = os.environ["OPENAI_BASE_URL"]
        self.base_url = self.base_url.rstrip("/")
        self.api_key = self.api_key or os.getenv("OPENAI_API_KEY")

    def judge(self, case: JudgeCase) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for online Judge evaluation")
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "你是严格、保守的电商客服质量评审员。"},
                {"role": "user", "content": build_judge_prompt(case)},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"judge API returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"judge API request failed: {exc.reason}") from exc
        content = body["choices"][0]["message"]["content"]
        return parse_judge_response(content)
