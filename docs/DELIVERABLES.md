# 交付物清单

## 可运行程序

- `src/cseval/`：数据、检索、指标、校准、Judge、报告和 CLI
- `pyproject.toml`：可安装的 Python 包和 `cseval` 命令
- `Makefile`：一键校验、测试和演示

## 示例数据

- 20 条电商客服知识
- 25 条 RAG 黄金集
- 40 条 Judge 人工/Judge 对照集

## 评测报告

运行 `make demo` 后生成：

- `reports/demo/index.html`
- `reports/demo/report.md`
- `reports/demo/rag_evaluation.json`
- `reports/demo/judge_calibration.json`
- `reports/demo/rag_predictions.jsonl`
- `reports/demo/judge_prompt_preview.md`
- `reports/demo/run_manifest.json`

## 规范与知识材料

- `docs/EVALUATION_SPEC.md`
- `docs/JUDGE_RUBRIC.md`
- `docs/DATA_CARD.md`

## 验证

- `tests/test_retrieval.py`
- `tests/test_rag.py`
- `tests/test_calibration.py`
- `tests/test_data.py`
- `tests/test_end_to_end.py`
- `tests/test_judge.py`
- `tests/test_statistics.py`
