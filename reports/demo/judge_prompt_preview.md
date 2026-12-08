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

<question>
普通现货多久发货？
</question>
<context>
[1] 现货订单通常在付款后48小时内发出，标准快递预计发出后3至5个自然日送达。
</context>
<reference_answer>
现货订单付款后48小时内发出，标准快递3至5个自然日送达。
</reference_answer>
<candidate_answer>
付款后48小时内发出，标准快递一般3至5个自然日送达。
</candidate_answer>
