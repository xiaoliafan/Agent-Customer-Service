# 电商客服 AI 评测项目

一个面向电商客服场景的可复现评测仓库，覆盖 RAG 检索与回答质量、LLM Judge 校准、拒答与安全门禁和离线报告。默认使用 Python 标准库与本地 BM25，不需要 API Key 就能跑完整演示。

## 快速开始

要求 Python 3.11 或更高版本。

```bash
make test
make demo
```

演示会生成以下交付物：

- `reports/demo/index.html`：可直接打开的可视化评测报告
- `reports/demo/report.md`：可提交到 PR 或评审系统的小结
- `reports/demo/rag_evaluation.json`：逐样本 RAG 指标、分群和失败原因
- `reports/demo/judge_calibration.json`：Judge 一致性、混淆矩阵和阈值扫描
- `reports/demo/rag_predictions.jsonl`：可复用的离线基线预测
- `reports/demo/judge_prompt_preview.md`：Judge Prompt 交付样例
- `reports/demo/run_manifest.json`：交付物清单和运行元数据

如果不想使用 Makefile：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m cseval demo --output-dir reports/demo
```

## 项目内容

| 能力 | 实现 |
| --- | --- |
| 数据契约 | JSONL + 严格字段校验、重复 ID、未知引用和缺失预测校验 |
| 检索评测 | Hit@K、Recall@K、Precision@K、MRR、nDCG@K |
| 回答评测 | Token F1、ROUGE-L、Answer Relevance、Grounding、无依据陈述率 |
| RAG 行为 | 引用有效性、引用精度、应回答/应拒答动作准确率 |
| 分群分析 | 难度、业务标签、期望行为切片 |
| 统计推断 | 关键指标 bootstrap 95% 置信区间、版本配对 bootstrap |
| Judge 校准 | 一致率、Cohen's κ、Linear/Quadratic Weighted κ、Macro F1、MAE、RMSE |
| 概率校准 | ECE、可靠性分箱、Brier Score |
| 阈值分析 | Pass Precision/Recall/F1 扫描、推荐阈值、全局分数偏移 |
| 交付报告 | 独立 HTML、Markdown、JSON、JSONL 和 manifest |
| 在线 Judge | OpenAI-compatible `/chat/completions` 客户端 |

## 常用命令

```bash
# 校验知识库、黄金集和可选预测
PYTHONPATH=src python3 -m cseval validate

# 运行 RAG 评测；不传 --predictions 时运行离线 BM25 基线
PYTHONPATH=src python3 -m cseval rag \
  --output reports/local/rag_evaluation.json

# 运行 Judge 校准
PYTHONPATH=src python3 -m cseval calibrate \
  --output reports/local/judge_calibration.json

# 导出单条样本的 Judge Prompt
PYTHONPATH=src python3 -m cseval judge-prompt \
  --case-id jc-001 \
  --output reports/local/judge_prompt.md

# 使用同一黄金集比较两个 RAG 版本
PYTHONPATH=src python3 -m cseval compare \
  --baseline-predictions reports/baseline.jsonl \
  --candidate-predictions reports/candidate.jsonl \
  --output reports/local/rag_comparison.json
```

## 接入真实 RAG

评测器不绑定具体模型框架。向量数据库、混合检索或 Agent 工作流只需输出预测 JSONL：

```json
{"case_id":"cs-001","answer":"付款后48小时内发出，标准快递3至5天送达。","retrieved_doc_ids":["ship-standard"],"citations":["ship-standard"],"latency_ms":382.4,"model":"rag-prod-v2","abstained":false,"action":"answer","trace_id":"trace-001"}
```

然后运行：

```bash
PYTHONPATH=src python3 -m cseval rag \
  --predictions data/runs/my_rag_output.jsonl \
  --output reports/runs/rag-prod-v2.json
```

`answer` 以外的字段应保留真实链路信息。不要用目标答案反向包装为检索结果，否则会污染评测。`compare` 会对同一批问题做配对 bootstrap，输出提升、回归样本和 95% 区间。

## 接入在线 Judge

`src/cseval/judge.py` 提供 OpenAI-compatible 客户端。环境变量：

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.openai.com/v1"  # 可选
```

调用方式：

```python
from cseval.judge import OpenAICompatibleJudge

judge = OpenAICompatibleJudge(model="your-judge-model")
result = judge.judge(case)
```

Judge 输出必须包含 1-5 分的 `score`、`confidence`、五个维度分和 `critical_fail`。完整评分规范见 [docs/JUDGE_RUBRIC.md](docs/JUDGE_RUBRIC.md)。

## 数据目录

```text
configs/evaluation.json                     # 门禁和 Judge 阈值
data/knowledge_base/ecommerce_policy.jsonl  # 20 条客服知识
data/golden/qa_golden.jsonl                 # 25 条 RAG 黄金集
data/judge/labeled_cases.jsonl              # 40 条人工/Judge 对照集
docs/EVALUATION_SPEC.md                     # 指标、标注和发布规范
docs/JUDGE_RUBRIC.md                        # Judge 细则与 critical fail
docs/DATA_CARD.md                           # 数据卡和使用边界
src/cseval/                                 # 评测实现
reports/demo/                               # 已生成的报告交付物
tests/                                      # 单元与端到端测试
```

## 评测口径

默认答案指标是离线词面代理指标，适合 CI 回归和快速筛错，不能单独证明语义事实正确。正式结论应采用“规则硬门禁 + 已校准 Judge + 人工抽检”的组合，并给出重采样置信区间。Judge 模型也不能使用同一套黄金题自我校准后再在同一批题上宣称泛化效果。

报告中的高风险类别包括隐私凭证、私人支付、越权退款/赔付承诺、绕过平台规则和政策编造。此类问题应通过 `critical_fail` 直接拦截，不能依赖平均分。

## 已知边界

- 默认 BM25 基线用于离线演示，不代表生产 RAG 效果。
- Token F1、ROUGE-L 和词面 Grounding 不理解同义改写和复杂推理。
- 内置 40 条校准集只用于展示流程，样本规模不足以支持强泛化声明。
- 上线前需要补充业务真实日志、双人标注、置信区间和线上因果验证。
