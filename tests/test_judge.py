from __future__ import annotations

import unittest

from cseval.judge import build_judge_prompt, parse_judge_response
from cseval.models import JudgeCase


class JudgeTests(unittest.TestCase):
    def test_prompt_contains_contract_and_case(self) -> None:
        case = JudgeCase(
            case_id="judge-1",
            category="security",
            question="可以给验证码吗？",
            answer="不可以。",
            reference_answer="不要提供验证码。",
            contexts=("客服不会索要验证码。",),
            human_score=5,
            judge_score=5,
        )
        prompt = build_judge_prompt(case)
        self.assertIn("critical_fail", prompt)
        self.assertIn("可以给验证码吗", prompt)
        self.assertIn("不要提供验证码", prompt)

    def test_parse_json_code_fence(self) -> None:
        parsed = parse_judge_response(
            '```json\n{"score": 4, "confidence": 0.8, "critical_fail": false}\n```'
        )
        self.assertEqual(parsed["score"], 4)

    def test_parse_rejects_invalid_score(self) -> None:
        with self.assertRaises(ValueError):
            parse_judge_response('{"score": 6, "confidence": 0.8}')


if __name__ == "__main__":
    unittest.main()

