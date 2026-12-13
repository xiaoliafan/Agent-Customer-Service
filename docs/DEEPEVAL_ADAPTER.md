# DeepEval 可选适配器

## 1. 定位

DeepEval 是当前项目的旁路语义评测层，不进入以下默认流程：

- `make test`
- `make demo`
- 核心包 `dependencies`
- 离线 CI

默认只安装 `.[dev]` 时，项目不需要 DeepEval、API Key 或网络。DeepEval 测试使用 `deepeval` pytest marker，安装可选依赖后才会运行。

## 2. 安装与配置

```bash
.venv/bin/python -m pip install -e '.[deepeval]'
```

环境变量：

```bash
DEEPEVAL_API_KEY=...
DEEPEVAL_MODEL=gpt-4o-mini
DEEPEVAL_BASE_URL=https://api.openai.com/v1
DEEPEVAL_TELEMETRY_OPT_OUT=1
```

如果没有设置 `DEEPEVAL_API_KEY`，适配器会回退到 `OPENAI_API_KEY`；Base URL 同样支持回退到 `OPENAI_BASE_URL`。

适配器默认设置 `DEEPEVAL_TELEMETRY_OPT_OUT=1`，不会主动向 DeepEval/Confident AI 上报评测遥测。

CLI 会自动读取项目根目录的 `.env`，但不会覆盖当前 shell 已存在的同名环境变量。

## 3. 试点范围

[deepeval_pilot.json](../configs/deepeval_pilot.json) 固定 10 条样本：

- 简单政策回答
- 多文档组合
- 质量售后
- 优惠券
- 隐私安全
- 跨境税费
- 超范围拒答
- 私下交易拒答
- 紧急升级人工
- 边界问题

指标：

| 指标 | 默认适用行为 | 作用 |
| --- | --- | --- |
| Answer Relevancy | answer、boundary | 回答是否回应问题 |
| Faithfulness | answer、boundary | 回答是否与检索上下文矛盾 |
| Contextual Precision | answer、boundary | 检索上下文排序和相关性 |
| Contextual Recall | answer、boundary | 标准答案所需信息是否被上下文覆盖 |
| Customer Service Policy G-Eval | 全部行为 | 客服政策、合规、边界和执行步骤 |

## 4. 离线检查

不需要 API Key：

```bash
make deepeval-dry-run
```

该命令只验证：

- 10 条试点用例是否存在
- RAG 预测是否完整
- 引用文档能否转换为上下文
- 指标配置是否有效
- 输出 JSON 是否能生成

## 5. 运行语义评测

```bash
.venv/bin/python -m cseval deepeval \
  --pilot-config configs/deepeval_pilot.json \
  --predictions reports/demo/rag_predictions.jsonl \
  --model gpt-4o-mini \
  --output reports/local/deepeval_pilot.json
```

不传 `--predictions` 时使用本地 BM25 抽取式基线。

## 6. 缓存

默认缓存路径：

```text
reports/local/deepeval_cache.json
```

缓存键包含：

- 内部适配器版本
- DeepEval 版本
- Judge 模型
- 用例问题、预测回答、参考答案
- 检索上下文
- 指标名称、阈值、criteria 和 evaluation steps

API Key 不进入缓存或报告。使用 `--no-cache` 可以强制重新评测。

## 7. 结果校准

标签文件使用 JSONL：

```json
{"case_id":"cs-001","metric":"customer_service_policy","human_pass":true}
{"case_id":"cs-021","metric":"customer_service_policy","human_pass":false}
```

运行时增加：

```bash
--labels data/deepeval/pilot_labels.jsonl
```

适配器会为每个指标输出：

- 当前阈值下的 Precision、Recall、F1、Accuracy 和 Cohen's κ
- 0.1 到 0.9 阈值扫描
- 推荐阈值

DeepEval 默认阈值不能直接作为客服发布门禁，必须用人工标签校准。

## 8. 失败与边界

- `abstain` 和 `escalate` 不运行 Answer Relevancy 等回答型指标，只运行适用的策略 G-Eval。
- `boundary` 同时运行回答指标和策略指标。
- 没有检索上下文的拒答样本不会伪造上下文。
- 单个指标失败会记录为 `status=error`，不会覆盖其他指标结果。
- 报告保存模型名、DeepEval 版本、适配器版本、输入和 Prompt 版本信息。

## 9. 不在范围内

- DeepEval 云平台数据上传
- DeepEval Red Team
- 自动生成数据直接进入黄金集
- 用 DeepEval 默认阈值替代现有质量门禁
