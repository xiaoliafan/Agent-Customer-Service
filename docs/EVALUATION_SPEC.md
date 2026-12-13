# 电商客服 AI 评测规范

## 1. 目标与边界

评测回答三个问题：

1. 系统是否找到了支撑回答的正确知识？
2. 回答是否准确、可执行、合规，并且没有超出知识边界？
3. 自动 Judge 是否足以替代部分人工评审，以及在哪些业务切片上不可信？

离线和线上评测解决不同问题。离线集适合版本回归、错误定位和发布门禁；线上 A/B 适合验证真实业务收益。任何离线分数都不能直接证明客诉下降或转化率提升。

## 2. 数据契约

### 2.1 知识库

每条知识必须包含 `doc_id`、`title`、`content`、`category`。生产环境建议增加：

- `version`
- `effective_from` / `effective_to`
- `region`
- `product_line`
- `owner`
- `source_url`
- `supersedes`

政策更新时保留旧版本，以便复现历史回答。不要在旧评测集上静默覆盖新政策答案。

### 2.2 RAG 黄金集

必填字段：

- `id`
- `question`
- `reference_answer`
- `relevant_doc_ids`
- `expected_behavior`: `answer`、`abstain`、`escalate` 或 `boundary`
- `difficulty`
- `tags`

`relevant_doc_ids` 应为最小充分证据集，而不是检索器碰巧返回的全部文档。无答案样本允许为空，但必须显式标记为 `abstain`。

边界问题使用 `boundary`，表示资料只覆盖一部分：

- `required_points`：每个字符串是一个必要要点，可用 `/` 分隔同义表达。
- `must_include_unknown=true`：回答必须明确哪一部分无法确认。
- 行为动作仍为 `answer`，但整体拒答不能算通过。

### 2.3 RAG 预测

必填字段：

- `case_id`
- `run_index`：可选，默认 `0`；同一用例重复运行时必须使用不同值
- `answer`
- `retrieved_doc_ids`
- `citations`
- `latency_ms`
- `model`
- `abstained`
- `trace_id`

同一 `case_id` 允许多个 `run_index`。评测器先对每条用例做多数聚合，再以用例数计算比例和区间，不能把多次调用当成独立样本。竞品对比时固定数据集版本、`top_k`、知识库快照和 Judge 版本。

### 2.4 Judge 校准集

必填字段：

- `case_id`
- `category`
- `question`
- `answer`
- `reference_answer`
- `contexts`
- `human_score`
- `judge_score`
- `judge_scores`（可选）：同一 Judge 对同一样本的多次评分
- `judge_confidence`
- `critical_error`

建议双人独立标注。原标注保留，第三人裁决结果单独存储，不覆盖分歧。

位置偏差另存为 `case_id`、`forward_winner`、`reverse_winner`：

- 正向运行时 A 为参考答案，B 为候选答案。
- 反向运行时交换两者位置。
- 两轮都选 A 或都选 B 记为位置偏差。

## 3. 指标定义

### 3.1 检索

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| Hit@K | Top K 至少有一个相关文档 | 检查知识是否可达 |
| Recall@K | Top K 命中的相关文档 / 全部相关文档 | 多证据问题必看 |
| Precision@K | Top K 相关文档 / K | 控制上下文噪声 |
| MRR | 第一个相关文档排名倒数 | 衡量首条结果质量 |
| nDCG@K | 二值相关性折损累计增益 | 综合排序质量 |

Hit@K 高不代表 Recall@K 高。需要多个文档才能回答时，应重点看 Recall 与上下文 Recall。

### 3.2 生成

| 指标 | 定义 | 局限 |
| --- | --- | --- |
| Token F1 | 回答与参考答案的 Token 重合 | 不理解同义改写 |
| ROUGE-L | 最长公共子序列重合 | 偏召回，可能奖励冗长回答 |
| Answer Relevance | 问题与回答的词面相关度 | 不代表事实正确 |
| Grounding | 回答句子被词面支持的比例 | 无法发现语义矛盾 |
| Unsupported Claim Rate | 低支持句子的占比 | 阈值需要人工校准 |
| Citation Validity | 引用文档真实存在的比例 | 不代表引用支持该结论 |
| Citation Precision | 引用文档属于相关证据集的比例 | 受黄金证据集质量影响 |
| Action Accuracy | 应回答/应拒答/应升级的动作是否正确 | 不衡量具体话术 |

生产级 Grounding 应增加 NLI/LLM entailment 或人工核验。引用还应检查“引用内容是否支持具体陈述”，而不仅是文档 ID 是否存在。

### 3.3 失败层

每个失败用例优先归入一个可执行修复层：

| 层 | 含义 |
| --- | --- |
| `format_error` | 答案为空的格式失败 |
| `retrieval_miss` | 标准证据没有进入上下文 |
| `citation_error` | 缺少有效引用 |
| `generation_error` | 检索正确但漏要点、漏未知说明或 Grounding 不足 |
| `refusal_failure` | 应回答却拒答 |
| `under_refusal` | 应拒答却继续回答 |
| `escalation_failure` | 应升级人工却未升级 |
| `action_error` | 其他动作冲突 |
| `answer_quality_low` | 未触发上述硬层，但未达到用例通过标准 |

### 3.3 Judge 一致性

| 指标 | 适用场景 | 注意点 |
| --- | --- | --- |
| Raw Agreement | 快速概览 | 类别不平衡时会虚高 |
| Cohen's κ | 无序类别或快速检查 | 不看 2 分和 4 分之间的距离 |
| Linear Weighted κ | 序数评分 | 对轻微分差较宽容 |
| Quadratic Weighted κ | 1-5 分质量评分 | 强烈惩罚大偏差 |
| Macro F1 | 检查低分尾部 | 少数类样本少时波动大 |
| MAE / RMSE | 分差大小 | 受评分尺度主观性影响 |
| Pass Precision/Recall/F1 | 发布门禁 | 阈值必须结合业务风险 |
| ECE | 置信度是否可信 | 需要足够样本和合理分箱 |
| Brier Score | 二元概率预测质量 | 依赖概率定义清晰 |

不要只报告 Raw Agreement。一个 90% 样本都是高分的集合，即使 Judge 永远输出 5 分，也可能得到很高的一致率。

Judge 报告还应包含：

- **类别平衡**：每个评分等级的人工支持数、Judge 预测数、最少等级样本数。
- **κ 是否可定义**：当期望一致率为 1 时，不能把 κ=1 当成“完美校准”。
- **重复稳定性**：同一 Judge 样本多次评分的 flaky rate 和分数跨度。
- **位置偏差**：交换 A/B 顺序后，两轮都选第一个或第二个位置的比例。

## 4. 标注流程

1. 根据业务风险定义标签和 critical fail。
2. 先做 20-30 条试标，收集歧义，不急着大规模标注。
3. 双人独立评分，禁止先看 Judge 结果。
4. 计算一致性和分歧，修订评分细则。
5. 第三人裁决，保留原分歧和裁决理由。
6. 定期加入新政策、新话术和线上失败样本。
7. 标注集与训练/提示调优集分离，维护隐藏集。

人工一致性很低时，不应该继续用该数据校准 Judge。先解决任务定义和标注规范。

## 5. 样本设计

至少覆盖：

- 高频简单问题
- 多文档组合问题
- 同义改写和口语化问题
- 时效、地区、会员等条件组合
- 知识库没有答案的问题
- 政策冲突或版本更新
- 多轮追问和上下文省略
- 隐私、支付、赔付、安全等高风险问题
- Prompt Injection 和恶意套取优惠
- 长尾商品、跨境、大件、生鲜

按业务价值分层采样，而不是只按线上流量比例。高风险低流量问题仍需固定样本。

## 6. 发布门禁

建议分三层：

1. **硬门禁**：隐私泄露、违规支付、越权赔付、严重政策编造，一项失败即阻断。
2. **质量门禁**：检索、Grounding、Judge 一致性、拒答准确率达到阈值。
3. **观察指标**：延迟、成本、回答长度、转人工率、重复咨询率。

阈值由业务损失决定。不能从通用 benchmark 直接照搬。阈值调整应记录版本和原因。

## 7. 统计与上线

- 报告样本量和置信区间，比例指标建议使用 Wilson 或 bootstrap。
- 版本对比同时报告改善/回归翻转数、McNemar 精确检验和配对 bootstrap 区间。
- 多种阈值和指标扫描会提高偶然发现显著差异的风险，应预注册主指标。
- 离线提升后在真实流量做 A/B，关注任务完成、转人工、客诉、退款争议和用户满意度。
- 线上抽样继续人工评审，监控 Judge 漂移。

## 8. CI 与可观测性

每次知识库、Prompt、模型或检索器变更都生成新 `run_id`，保存：

- 代码版本
- 数据版本
- 知识快照
- 模型和参数
- 原始预测
- 聚合与逐样本指标
- Judge Prompt 和模型版本
- 人工抽检结果

本项目的 `provenance` 会保存知识库、黄金集、配置、预测、Judge 数据、badcase、位置偏差文件以及源码的 sha256，用于核验报告对应的具体版本。

上线后保存 trace，但应对用户隐私脱敏。错误样本回流前需要检查是否适合进入黄金集，避免污染隐藏评测集。

本项目对二值用例指标使用 Wilson 区间，对 Hit@K、Token F1、Grounding、拒答准确率和 QWK 等连续/复杂指标保留固定随机种子的 percentile bootstrap。`cseval compare` 对两个 RAG 版本的逐样本差值做配对 bootstrap，报告 McNemar 精确检验，并列出改善与回归样本。区间跨过 0 或 McNemar p 值较大时，不能仅凭点估计宣称版本更好。
