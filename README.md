# 电商客服 AI 评测项目

一个面向电商客服场景的可复现评测仓库，覆盖 RAG 检索与回答质量、LLM Judge 校准、拒答与安全门禁和离线报告。默认使用 Python 标准库与本地 BM25，不需要 API Key 就能跑完整演示。

## 快速开始

要求 Python 3.11 或更高版本。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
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
.venv/bin/python -m pytest -q
.venv/bin/python -m cseval demo --output-dir reports/demo
```

现有测试仍使用 `unittest.TestCase` 编写，pytest 会原样收集。迁移期间可以运行 `make test-unittest` 使用标准库测试运行器；新测试建议直接使用 pytest 函数、fixture 和 parametrize。

## 项目内容

| 能力 | 实现 |
| --- | --- |
| 数据契约 | JSONL + 严格字段校验、重复 ID、未知引用和缺失预测校验 |
| 检索评测 | Hit@K、Recall@K、Precision@K、MRR、nDCG@K |
| 回答评测 | Token F1、ROUGE-L、Answer Relevance、Grounding、无依据陈述率 |
| RAG 行为 | 引用有效性、引用精度、回答/拒答/转人工/边界动作准确率 |
| 重复运行 | `run_index`、用例级 majority@k、flaky rate |
| 分群分析 | 难度、业务标签、答案/拒答/升级/边界行为切片 |
| 统计推断 | Wilson 比例区间、bootstrap、配对 bootstrap、McNemar 精确检验 |
| Judge 校准 | 一致率、Cohen's κ、Linear/Quadratic Weighted κ、Macro F1、MAE、RMSE |
| 概率校准 | ECE、可靠性分箱、Brier Score |
| 阈值分析 | Pass Precision/Recall/F1 扫描、推荐阈值、全局分数偏移 |
| Judge 偏差 | 类别不平衡提示、重复评分 flaky、A/B 位置偏差 |
| 失败归因 | 检索、生成、引用、拒答、升级、格式和动作分层 |
| 发布门禁 | 指标阈值、badcase must-pass 回归、Wilson 用例通过率 |
| 版本冻结 | 数据、配置、Judge rubric、源码和运行参数 sha256 |
| 交付报告 | 独立 HTML、Markdown、JSON、JSONL 和 manifest |
| 在线 Judge | OpenAI-compatible `/chat/completions` 客户端 |
| DeepEval | 可选语义评测适配器，默认不安装、不运行、不联网 |

## 常用命令

```bash
# 校验知识库、黄金集和可选预测
PYTHONPATH=src python3 -m cseval validate

# 运行 RAG 评测；不传 --predictions 时运行离线 BM25 基线
PYTHONPATH=src python3 -m cseval rag \
  --output reports/local/rag_evaluation.json

# 离线基线重复 5 次，并按用例 majority 聚合
PYTHONPATH=src python3 -m cseval rag --repeats 5 \
  --output reports/local/rag_repeated.json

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
{"case_id":"cs-001","run_index":0,"answer":"付款后48小时内发出，标准快递3至5天送达。","retrieved_doc_ids":["ship-standard"],"citations":["ship-standard"],"latency_ms":382.4,"model":"rag-prod-v2","abstained":false,"action":"answer","trace_id":"trace-001"}
```

然后运行：

```bash
PYTHONPATH=src python3 -m cseval rag \
  --predictions data/runs/my_rag_output.jsonl \
  --output reports/runs/rag-prod-v2.json
```

同一 `case_id` 可以出现多次，但必须提供不同的非负整数 `run_index`。评测器先按用例聚合 majority 结果，再以用例数作为统计样本，避免把重复调用误当成独立样本。`answer` 以外的字段应保留真实链路信息。不要用目标答案反向包装为检索结果，否则会污染评测。`compare` 会输出配对 bootstrap、McNemar 检验、改善样本和回归样本。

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

## 可选 DeepEval

DeepEval 不在默认依赖和测试链路中。只有显式安装和运行 `cseval deepeval` 时才加载。

```bash
.venv/bin/python -m pip install -e '.[deepeval]'
make deepeval-dry-run
```

真实语义评测需要 OpenAI-compatible Judge：

```bash
export DEEPEVAL_API_KEY="..."
export DEEPEVAL_MODEL="gpt-4o-mini"
export DEEPEVAL_BASE_URL="https://api.openai.com/v1"

.venv/bin/python -m cseval deepeval \
  --pilot-config configs/deepeval_pilot.json \
  --output reports/local/deepeval_pilot.json
```

试点固定 10 条代表性用例，运行 Answer Relevancy、Faithfulness、Contextual Precision、Contextual Recall 和客服政策 G-Eval。结果写入版本化 JSON 缓存；可使用 `--labels` 提供人工通过/失败标签，生成阈值校准建议。完整说明见 [docs/DEEPEVAL_ADAPTER.md](docs/DEEPEVAL_ADAPTER.md)。

## 数据目录

```text
configs/evaluation.json                     # 重复次数、门禁和 Judge 阈值
configs/deepeval_pilot.json                 # 10 条 DeepEval 试点和指标配置
data/knowledge_base/ecommerce_policy.jsonl  # 20 条客服知识
data/golden/qa_golden.jsonl                 # 26 条 RAG 黄金集
data/judge/labeled_cases.jsonl              # 40 条人工/Judge 对照集
data/judge/position_bias.jsonl              # A/B 顺序交换位置偏差样本
data/badcases/regression_badcases.jsonl     # must-pass 回归 badcase
docs/EVALUATION_SPEC.md                     # 指标、标注和发布规范
docs/JUDGE_RUBRIC.md                        # Judge 细则与 critical fail
docs/DATA_CARD.md                           # 数据卡和使用边界
src/cseval/                                 # 评测实现
reports/demo/                               # 已生成的报告交付物
tests/                                      # 单元与端到端测试
src/cseval/adapters/                        # 可选外部评测框架适配器
```

## 评测口径

默认答案指标是离线词面代理指标，适合 CI 回归和快速筛错，不能单独证明语义事实正确。正式结论应采用“规则硬门禁 + 已校准 Judge + 人工抽检”的组合，并给出 Wilson 或重采样置信区间。边界问题必须同时回答已知部分并明确未知部分，不能用整体拒答替代。Judge 模型也不能使用同一套黄金题自我校准后再在同一批题上宣称泛化效果。

报告中的高风险类别包括隐私凭证、私人支付、越权退款/赔付承诺、绕过平台规则和政策编造。此类问题应通过 `critical_fail` 直接拦截，不能依赖平均分。

## 已知边界

- 默认 BM25 基线用于离线演示，不代表生产 RAG 效果。
- Token F1、ROUGE-L 和词面 Grounding 不理解同义改写和复杂推理。
- 内置 40 条校准集只用于展示流程，样本规模不足以支持强泛化声明。
- 上线前需要补充业务真实日志、双人标注、置信区间和线上因果验证。
