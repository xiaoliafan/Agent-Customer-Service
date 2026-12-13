from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .data import write_json


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _status_label(status: str) -> str:
    return {
        "pass": "通过",
        "review": "需复核",
        "fail": "未通过",
        "strong": "强一致",
        "acceptable": "可接受",
        "moderate": "中等",
        "weak": "弱一致",
    }.get(status, status)


def _failure_label(layer: str) -> str:
    return {
        "retrieval_miss": "检索未命中",
        "generation_error": "生成/要点错误",
        "citation_error": "引用错误",
        "refusal_failure": "应回答却拒答",
        "under_refusal": "应拒答却回答",
        "escalation_failure": "未正确升级",
        "format_error": "格式错误",
        "answer_quality_low": "答案质量不足",
        "action_error": "动作错误",
        "none": "无",
    }.get(layer, layer or "未知")


def _metric_table(metrics: list[tuple[str, str, str]]) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td>"
        f"<td>{html.escape(note)}</td></tr>"
        for label, value, note in metrics
    )
    return (
        "<table><thead><tr><th>指标</th><th>结果</th><th>口径</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _gate_rows(gates: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for gate in gates:
        is_count = gate["metric"] in {"badcase_failures"}
        value_text = str(int(gate["value"])) if is_count else _pct(gate["value"])
        threshold_text = (
            str(int(gate["threshold"])) if is_count else _pct(gate["threshold"])
        )
        is_max = gate["operator"] == "<="
        normalized = (
            min(1.0, gate["threshold"] / gate["value"])
            if is_max and gate["value"]
            else min(1.0, gate["value"] / gate["threshold"])
            if gate["threshold"]
            else 0.0
        )
        status = gate["status"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(gate['label'])}</td>"
            f"<td>{value_text}</td>"
            f"<td>{gate['operator']} {threshold_text}</td>"
            "<td class=\"bar-cell\">"
            f"<span class=\"bar bar-{status}\" style=\"width:{max(2, normalized * 100):.1f}%\"></span>"
            "</td>"
            f"<td><span class=\"pill pill-{status}\">{_status_label(status)}</span></td>"
            "</tr>"
        )
    return "".join(rows)


def _slice_rows(rag_result: dict[str, Any]) -> str:
    rows: list[str] = []
    for dimension, groups in rag_result["slices"].items():
        for name, value in groups.items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(dimension)}</td>"
                f"<td>{html.escape(name)}</td>"
                f"<td>{value['count']}</td>"
                f"<td>{_pct(value['retrieval_hit_at_k'])}</td>"
                f"<td>{_pct(value['answer_token_f1'])}</td>"
                f"<td>{_pct(value['grounding'])}</td>"
                f"<td>{_pct(value['case_pass_rate'])}</td>"
                "</tr>"
            )
    return "".join(rows)


def _failed_rows(rag_result: dict[str, Any]) -> str:
    results = {row["case_id"]: row for row in rag_result["case_results"]}
    rows: list[str] = []
    for case_id in rag_result["failed_case_ids"][:10]:
        row = results[case_id]
        reasons = [_failure_label(row["failure_layer"])]
        if row["flaky"]:
            reasons.append("多次运行不一致")
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(case_id)}</code></td>"
            f"<td>{html.escape(row['question'])}</td>"
            f"<td>{html.escape('、'.join(reasons))}</td>"
            f"<td>{_pct(row['grounding'])}</td>"
            "</tr>"
        )
    if not rows:
        return "<tr><td colspan=\"4\">没有触发失败条件的样本。</td></tr>"
    return "".join(rows)


def _confusion_table(calibration: dict[str, Any]) -> str:
    matrix = calibration["baseline"]["confusion_matrix"]
    header = "".join(f"<th>Judge {index}</th>" for index in range(1, 6))
    rows: list[str] = []
    for index, values in enumerate(matrix, start=1):
        cells = "".join(
            f"<td class=\"{'diag' if row_index == index - 1 else ''}\">{value}</td>"
            for row_index, value in enumerate(values)
        )
        rows.append(f"<tr><th>人工 {index}</th>{cells}</tr>")
    return (
        "<table class=\"matrix\"><thead><tr><th>人工 \\ Judge</th>"
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _threshold_rows(calibration: dict[str, Any]) -> str:
    rows: list[str] = []
    recommended = calibration["recommended_pass_threshold"]
    for row in calibration["threshold_sweep"]:
        marker = " class=\"recommended\"" if row["threshold"] == recommended else ""
        rows.append(
            f"<tr{marker}>"
            f"<td>≥ {row['threshold']} 分</td>"
            f"<td>{_pct(row['pass_rate'])}</td>"
            f"<td>{_pct(row['precision'])}</td>"
            f"<td>{_pct(row['recall'])}</td>"
            f"<td>{_pct(row['f1'])}</td>"
            "</tr>"
        )
    return "".join(rows)


def _judge_slice_rows(calibration: dict[str, Any]) -> str:
    rows: list[str] = []
    for category, value in calibration["slices"].items():
        rows.append(
            "<tr>"
            f"<td>{html.escape(category)}</td>"
            f"<td>{value['count']}</td>"
            f"<td>{_pct(value['raw_agreement'])}</td>"
            f"<td>{value['quadratic_weighted_kappa']:.3f}</td>"
            f"<td>{value['mae']:.3f}</td>"
            "</tr>"
        )
    return "".join(rows)


def _html_report(
    rag_result: dict[str, Any],
    calibration: dict[str, Any],
    run_metadata: dict[str, Any],
) -> str:
    rag = rag_result["summary"]
    judge = calibration["baseline"]
    rag_ci = rag_result["confidence_intervals"]
    judge_ci = calibration["confidence_intervals"]
    stability = calibration.get("stability", {})
    position_bias = calibration.get("position_bias", {})
    bias_diagnostics = calibration.get("bias_diagnostics", {})
    badcase = rag_result.get("badcase_regression", {})
    gate_status = rag_result["quality_gate_status"]
    calib_status = calibration["calibration_status"]
    generated_at = html.escape(
        run_metadata.get("generated_at", datetime.now().astimezone().isoformat(timespec="seconds"))
    )
    model = html.escape(run_metadata.get("model", "extractive-bm25-v1"))
    rag_metrics = _metric_table(
        [
            (
                "Hit@5",
                _pct(rag["retrieval_hit_at_k"]),
                (
                    f"95% CI {_pct(rag_ci['retrieval_hit_at_k']['lower'])}"
                    f"–{_pct(rag_ci['retrieval_hit_at_k']['upper'])}"
                ),
            ),
            ("MRR", f"{rag['retrieval_mrr']:.3f}", "首个相关文档排名的倒数均值"),
            ("nDCG@5", f"{rag['retrieval_ndcg_at_k']:.3f}", "二值相关性折损累计增益"),
            ("Context Precision", _pct(rag["context_precision"]), "Top 5 中相关文档占比"),
            (
                "用例通过率",
                _pct(rag["case_pass_rate"]),
                (
                    "多数运行通过；Wilson 95% CI "
                    f"{_pct(rag_ci['case_pass_rate']['lower'])}"
                    f"–{_pct(rag_ci['case_pass_rate']['upper'])}"
                ),
            ),
            (
                "Flaky Rate",
                _pct(rag_result["run_summary"]["flaky_rate"]),
                f"{rag_result['run_summary']['mean_runs_per_case']:.1f} 次/用例",
            ),
            (
                "Answer Token F1",
                _pct(rag["answer_token_f1"]),
                (
                    "词面代理；95% CI "
                    f"{_pct(rag_ci['answer_token_f1']['lower'])}"
                    f"–{_pct(rag_ci['answer_token_f1']['upper'])}"
                ),
            ),
            ("ROUGE-L", _pct(rag["rouge_l"]), "最长公共子序列召回式重合"),
            (
                "Grounding",
                _pct(rag["grounding"]),
                (
                    "词面支持；95% CI "
                    f"{_pct(rag_ci['grounding']['lower'])}"
                    f"–{_pct(rag_ci['grounding']['upper'])}"
                ),
            ),
            ("无依据陈述率", _pct(rag["unsupported_claim_rate"]), "低支持句占比，越低越好"),
            ("引用有效率", _pct(rag["citation_validity"]), "引用文档存在于知识库的比例"),
            ("拒答准确率", _pct(rag["abstention_accuracy"]), "应回答/应拒答的动作正确率"),
            (
                "动作准确率",
                _pct(rag["action_accuracy"]),
                "回答、拒答、升级人工三类动作正确率",
            ),
            ("P95 延迟", f"{rag['latency_p95_ms']:.1f} ms", "本地离线检索链路"),
        ]
    )
    judge_metrics = _metric_table(
        [
            (
                "原始一致率",
                _pct(judge["raw_agreement"]),
                (
                    "95% CI "
                    f"{_pct(judge_ci['raw_agreement']['lower'])}"
                    f"–{_pct(judge_ci['raw_agreement']['upper'])}"
                ),
            ),
            ("Cohen's κ", f"{judge['cohen_kappa']:.3f}", "类别级一致性，未考虑距离"),
            (
                "Quadratic κ",
                f"{judge['quadratic_weighted_kappa']:.3f}",
                (
                    "95% CI "
                    f"{judge_ci['quadratic_weighted_kappa']['lower']:.3f}"
                    f"–{judge_ci['quadratic_weighted_kappa']['upper']:.3f}"
                ),
            ),
            ("Macro F1", _pct(judge["macro_f1"]), "各评分类别等权平均"),
            ("MAE", f"{judge['mae']:.3f}", "绝对分差的平均值"),
            ("Pass F1", _pct(judge["pass_precision_recall_f1"]["f1"]), "人工≥4 为正类"),
            ("ECE", f"{judge['ece']:.3f}", "按 Judge 置信度分箱的校准误差"),
            ("Brier Score", f"{judge['brier_score']:.3f}", "二元通过概率的均方误差"),
            (
                "Judge Flaky Rate",
                _pct(stability["flaky_rate"]) if stability.get("flaky_rate") is not None else "N/A",
                "同一 Judge 样本多次评分的稳定性",
            ),
            (
                "位置偏差率",
                _pct(position_bias["position_bias_rate"])
                if position_bias.get("position_bias_rate") is not None
                else "N/A",
                "交换 A/B 后仍固定选择同一位置的比例",
            ),
        ]
    )
    shift = calibration["calibrated"]
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>电商客服 AI 评测报告</title>
  <style>
    :root {{
      --ink:#102a43; --muted:#62748a; --line:#d9e2ea; --paper:#f4f7f9;
      --white:#fff; --navy:#12344d; --blue:#1f5fa8; --green:#167557;
      --orange:#b65f12; --red:#b42318; --soft-green:#e9f6f0; --soft-red:#fef0ee;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
    a {{ color:var(--blue); text-decoration:none; }}
    .topline {{ height:5px; background:linear-gradient(90deg,var(--orange) 0 18%,var(--navy) 18%); }}
    .shell {{ max-width:1180px; margin:0 auto; padding:0 28px 60px; }}
    .nav {{ display:flex; align-items:center; justify-content:space-between; padding:22px 0; }}
    .brand {{ font-weight:800; letter-spacing:.04em; }}
    .brand span {{ display:inline-grid; place-items:center; width:32px; height:32px;
      background:var(--navy); color:white; border-radius:7px; margin-right:9px; font-size:12px; }}
    .nav-links {{ display:flex; gap:22px; font-size:13px; color:var(--muted); }}
    .hero {{ display:grid; grid-template-columns:1.55fr .8fr; gap:42px; padding:34px 0 38px;
      border-top:1px solid var(--line); }}
    .eyebrow {{ color:var(--orange); font-weight:700; font-size:12px; letter-spacing:.08em; }}
    h1 {{ font-size:42px; line-height:1.15; margin:10px 0 14px; letter-spacing:0; }}
    .lede {{ max-width:680px; color:var(--muted); line-height:1.8; margin:0; }}
    .release {{ border-left:4px solid var(--orange); padding:5px 0 5px 20px; align-self:end; }}
    .release-label {{ font-size:12px; color:var(--muted); margin-bottom:8px; }}
    .release strong {{ display:block; font-size:23px; margin-bottom:8px; }}
    .release small {{ color:var(--muted); line-height:1.6; }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:30px; }}
    .kpi {{ background:var(--white); border:1px solid var(--line); border-radius:7px; padding:19px 20px; }}
    .kpi-label {{ color:var(--muted); font-size:12px; }}
    .kpi-value {{ font-size:29px; font-weight:780; margin:8px 0 4px; }}
    .kpi-note {{ font-size:12px; color:var(--muted); }}
    section {{ background:var(--white); border:1px solid var(--line); border-radius:8px;
      padding:28px 30px; margin-bottom:22px; }}
    .section-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:20px;
      margin-bottom:20px; }}
    h2 {{ font-size:22px; margin:0 0 6px; letter-spacing:0; }}
    .section-head p {{ color:var(--muted); margin:0; line-height:1.6; max-width:720px; }}
    h3 {{ font-size:15px; margin:26px 0 12px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ text-align:left; padding:10px 12px; border-bottom:1px solid var(--line); vertical-align:middle; }}
    thead th {{ color:var(--muted); font-weight:600; background:#f8fafb; }}
    tbody th {{ font-weight:600; }}
    code {{ background:#eef3f6; padding:2px 5px; border-radius:4px; }}
    .pill {{ display:inline-block; padding:4px 9px; border-radius:999px; font-size:11px; font-weight:700; }}
    .pill-pass {{ color:var(--green); background:var(--soft-green); }}
    .pill-fail,.pill-review {{ color:var(--red); background:var(--soft-red); }}
    .bar-cell {{ width:20%; min-width:120px; }}
    .bar {{ display:block; height:7px; border-radius:2px; }}
    .bar-pass {{ background:var(--green); }} .bar-fail,.bar-review {{ background:var(--red); }}
    .two-col {{ display:grid; grid-template-columns:1.05fr .95fr; gap:28px; }}
    .callout {{ background:#f7fafb; border-left:3px solid var(--blue); padding:16px 18px;
      color:#324c63; line-height:1.7; font-size:13px; margin-top:18px; }}
    .matrix td {{ text-align:center; min-width:52px; }}
    .matrix th {{ text-align:center; }}
    .matrix td.diag {{ background:var(--soft-green); font-weight:800; color:var(--green); }}
    tr.recommended td {{ background:#fff7eb; font-weight:700; }}
    .actions {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:18px; }}
    .action {{ border-top:3px solid var(--blue); background:#f8fafb; padding:17px; }}
    .action strong {{ display:block; margin-bottom:8px; }}
    .action p {{ margin:0; color:var(--muted); font-size:13px; line-height:1.7; }}
    footer {{ display:flex; justify-content:space-between; gap:20px; color:var(--muted);
      font-size:12px; padding-top:18px; border-top:1px solid var(--line); }}
    @media (max-width:820px) {{
      .shell {{ padding:0 16px 40px; }} .nav-links {{ display:none; }}
      .hero,.two-col {{ grid-template-columns:1fr; gap:24px; }}
      h1 {{ font-size:34px; }} .kpis {{ grid-template-columns:repeat(2,1fr); }}
      .actions {{ grid-template-columns:1fr; }} section {{ padding:22px 18px; }}
      .table-wrap {{ overflow-x:auto; }}
    }}
  </style>
</head>
<body>
  <div class="topline"></div>
  <main class="shell">
    <nav class="nav">
      <div class="brand"><span>CS</span>QUALITY LAB</div>
      <div class="nav-links"><a href="#rag">RAG 评测</a><a href="#judge">Judge 校准</a><a href="#actions">发布建议</a></div>
    </nav>
    <header class="hero">
      <div>
        <div class="eyebrow">ECOMMERCE CUSTOMER SERVICE / EVALUATION REPORT</div>
        <h1>客服 AI 质量评测<br>与 Judge 校准报告</h1>
        <p class="lede">覆盖知识检索、答案生成、引用、拒答和 LLM Judge 一致性。本报告由仓库内数据与命令自动生成，指标口径和失败样本可追溯到原始 JSON。</p>
      </div>
      <div class="release">
        <div class="release-label">QUALITY GATE</div>
        <strong>{_status_label(gate_status)} / {_status_label(calib_status)}</strong>
        <small>RAG 质量门禁 {rag_result['quality_gate_score']:.0%} 通过；Badcase {_status_label(badcase.get('status', 'not_run'))}；Judge 校准状态为 {calib_status}，偏差检查为 {_status_label(bias_diagnostics.get('status', 'not_run'))}。进入线上灰度前仍需人工抽检关键高风险场景。</small>
      </div>
    </header>
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">检索 Hit@5</div><div class="kpi-value">{_pct(rag['retrieval_hit_at_k'])}</div><div class="kpi-note">{rag_result['cases']} 条黄金样本</div></div>
      <div class="kpi"><div class="kpi-label">答案 Token F1</div><div class="kpi-value">{_pct(rag['answer_token_f1'])}</div><div class="kpi-note">词面代理指标</div></div>
      <div class="kpi"><div class="kpi-label">用例通过率</div><div class="kpi-value">{_pct(rag['case_pass_rate'])}</div><div class="kpi-note">majority@{rag_result['run_summary']['mean_runs_per_case']:.0f}</div></div>
      <div class="kpi"><div class="kpi-label">Judge ECE</div><div class="kpi-value">{judge['ece']:.3f}</div><div class="kpi-note">目标 ≤ 0.100</div></div>
    </div>
    <section id="rag">
      <div class="section-head"><div><h2>RAG 评测</h2><p>检索、上下文、答案和动作分别评估，避免最终答案分数掩盖检索或拒答问题。</p></div><span class="pill pill-{gate_status}">{_status_label(gate_status)}</span></div>
      <div class="table-wrap"><table><thead><tr><th>质量门禁</th><th>当前值</th><th>目标</th><th>完成度</th><th>状态</th></tr></thead><tbody>{_gate_rows(rag_result['quality_gates'])}</tbody></table></div>
      <div class="two-col">
        <div><h3>核心指标</h3>{rag_metrics}</div>
        <div><h3>口径说明</h3><div class="callout">离线 Token F1、ROUGE-L 和 Grounding 都是词面代理指标，适合回归和快速筛选，不能单独证明语义事实正确。重复运行先按用例聚合，比例区间使用 Wilson；失败按检索、生成、引用、拒答和格式分层。</div><h3>失败样本</h3><div class="table-wrap"><table><thead><tr><th>样本</th><th>问题</th><th>触发原因</th><th>Grounding</th></tr></thead><tbody>{_failed_rows(rag_result)}</tbody></table></div></div>
      </div>
      <h3>分群结果</h3>
      <div class="table-wrap"><table><thead><tr><th>维度</th><th>分组</th><th>样本</th><th>Hit@5</th><th>Token F1</th><th>Grounding</th><th>用例通过率</th></tr></thead><tbody>{_slice_rows(rag_result)}</tbody></table></div>
    </section>
    <section id="judge">
      <div class="section-head"><div><h2>LLM Judge 校准</h2><p>不把“一致率”当作唯一结论；同时检查序数偏差、正类召回、置信度和不同业务分群。</p></div><span class="pill pill-review">{calib_status}</span></div>
      <div class="two-col">
        <div><h3>一致性指标</h3>{judge_metrics}<div class="callout">最少等级样本数 <strong>{judge['class_balance']['minority_support']}</strong>。类别严重不均衡时 Raw Agreement 和 κ 会失真，需结合混淆矩阵与分类别指标阅读。</div></div>
        <div><h3>人工 × Judge 混淆矩阵</h3>{_confusion_table(calibration)}<div class="callout">位置偏差 <strong>{_pct(position_bias['position_bias_rate']) if position_bias.get('position_bias_rate') is not None else 'N/A'}</strong>；Judge 重复 flaky <strong>{_pct(stability['flaky_rate']) if stability.get('flaky_rate') is not None else 'N/A'}</strong>。推荐全局分数偏移 <strong>{shift['shift']:+.1f}</strong>，Quadratic κ 变化 <strong>{shift['quadratic_weighted_kappa_delta']:+.3f}</strong>，MAE 变化 <strong>{shift['mae_delta']:+.3f}</strong>。</div></div>
      </div>
      <div class="two-col">
        <div><h3>通过阈值扫描</h3><div class="table-wrap"><table><thead><tr><th>阈值</th><th>Pass Rate</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{_threshold_rows(calibration)}</tbody></table></div></div>
        <div><h3>业务分群</h3><div class="table-wrap"><table><thead><tr><th>类别</th><th>样本</th><th>一致率</th><th>QWK</th><th>MAE</th></tr></thead><tbody>{_judge_slice_rows(calibration)}</tbody></table></div></div>
      </div>
    </section>
    <section id="actions">
      <div class="section-head"><div><h2>发布建议</h2><p>基于当前离线结果给出优先级，不把单一项目指标直接外推为线上业务收益。</p></div></div>
      <div class="actions">
        <div class="action"><strong>1. 先修高风险错答</strong><p>安全、隐私、越权赔付应使用规则门禁和 critical fail 硬拦截，优先于平均分优化。</p></div>
        <div class="action"><strong>2. 扩充边界样本</strong><p>针对低分尾部、拒答与多轮追问补充双人标注样本，并保留标注分歧。</p></div>
        <div class="action"><strong>3. 再做小流量验证</strong><p>上线后监控转人工率、重复咨询、客诉和任务完成率，并与离线指标做相关性分析。</p></div>
      </div>
    </section>
    <footer><span>Model: {model} · Generated: {generated_at}</span><span>Schema 1.0 · Reproducible artifact</span></footer>
  </main>
</body>
</html>
"""


def _markdown_report(
    rag_result: dict[str, Any],
    calibration: dict[str, Any],
    run_metadata: dict[str, Any],
) -> str:
    rag = rag_result["summary"]
    judge = calibration["baseline"]
    badcase = rag_result.get("badcase_regression", {})
    stability = calibration.get("stability", {})
    position_bias = calibration.get("position_bias", {})
    bias_diagnostics = calibration.get("bias_diagnostics", {})
    gate_lines = "\n".join(
        (
            f"| {gate['label']} | {int(gate['value'])} | {gate['operator']} "
            f"{int(gate['threshold'])} | {_status_label(gate['status'])} |"
            if gate["metric"] == "badcase_failures"
            else f"| {gate['label']} | {_pct(gate['value'])} | {gate['operator']} "
            f"{_pct(gate['threshold'])} | {_status_label(gate['status'])} |"
        )
        for gate in rag_result["quality_gates"]
    )
    failed = ", ".join(rag_result["failed_case_ids"]) or "无"
    return f"""# 电商客服 AI 评测报告

生成时间：{run_metadata.get('generated_at', '')}

模型/策略：`{run_metadata.get('model', 'extractive-bm25-v1')}`

样本数：{rag_result['cases']} 条 RAG 黄金集，{calibration['baseline']['cases']} 条 Judge 校准集

## 结论

- RAG 质量门禁：**{_status_label(rag_result['quality_gate_status'])}**，通过率 {rag_result['quality_gate_score']:.1%}。
- Judge 校准状态：**{calibration['calibration_status']}**。
- Judge 偏差检查：**{bias_diagnostics.get('status', 'not_run')}**。
- Badcase 回归状态：**{badcase.get('status', 'not_run')}**。
- RAG 用例通过率：**{_pct(rag['case_pass_rate'])}**，Flaky Rate：**{_pct(rag_result['run_summary']['flaky_rate'])}**。
- Judge Quadratic Weighted Kappa：**{judge['quadratic_weighted_kappa']:.3f}**。
- 推荐 Judge 通过阈值：**≥ {calibration['recommended_pass_threshold']} 分**。
- 建议全局分数偏移：**{calibration['calibrated']['shift']:+.1f}**。
- 建议：{calibration['recommendation']}

## RAG 指标

| 指标 | 结果 |
|---|---:|
| Hit@5 | {_pct(rag['retrieval_hit_at_k'])} |
| MRR | {rag['retrieval_mrr']:.3f} |
| nDCG@5 | {rag['retrieval_ndcg_at_k']:.3f} |
| Context Precision | {_pct(rag['context_precision'])} |
| 用例通过率 | {_pct(rag['case_pass_rate'])} |
| 预测运行数 | {rag_result['prediction_runs']} |
| Flaky Rate | {_pct(rag_result['run_summary']['flaky_rate'])} |
| Answer Token F1 | {_pct(rag['answer_token_f1'])} |
| ROUGE-L | {_pct(rag['rouge_l'])} |
| Grounding | {_pct(rag['grounding'])} |
| 无依据陈述率 | {_pct(rag['unsupported_claim_rate'])} |
| 引用有效率 | {_pct(rag['citation_validity'])} |
| 拒答准确率 | {_pct(rag['abstention_accuracy'])} |
| 动作准确率 | {_pct(rag['action_accuracy'])} |
| P95 延迟 | {rag['latency_p95_ms']:.1f} ms |

## 质量门禁

| 指标 | 当前值 | 目标 | 状态 |
|---|---:|---:|---|
{gate_lines}

失败样本：{failed}

## Judge 校准

| 指标 | 结果 |
|---|---:|
| 原始一致率 | {_pct(judge['raw_agreement'])} |
| Cohen's Kappa | {judge['cohen_kappa']:.3f} |
| Linear Weighted Kappa | {judge['linear_weighted_kappa']:.3f} |
| Quadratic Weighted Kappa | {judge['quadratic_weighted_kappa']:.3f} |
| Macro F1 | {_pct(judge['macro_f1'])} |
| MAE | {judge['mae']:.3f} |
| Pass F1 | {_pct(judge['pass_precision_recall_f1']['f1'])} |
| ECE | {judge['ece']:.3f} |
| Brier Score | {judge['brier_score']:.3f} |
| Judge Flaky Rate | {_pct(stability['flaky_rate']) if stability.get('flaky_rate') is not None else 'N/A'} |
| 位置偏差率 | {_pct(position_bias['position_bias_rate']) if position_bias.get('position_bias_rate') is not None else 'N/A'} |
| 最少等级样本数 | {judge['class_balance']['minority_support']} |

失败层分布：`{json.dumps(rag_result['failure_layer_counts'], ensure_ascii=False)}`。

置信度分箱、分类别结果、位置偏差和混淆矩阵详见 `judge_calibration.json`。离线词面指标不等同于语义事实正确，正式发布应叠加人工评审、关键风险规则门禁和置信区间。
"""


def write_reports(
    rag_result: dict[str, Any],
    calibration: dict[str, Any],
    output_dir: str | Path,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    metadata = {
        **(run_metadata or {}),
        "generated_at": (run_metadata or {}).get(
            "generated_at",
            datetime.now().astimezone().isoformat(timespec="seconds"),
        ),
    }
    write_json(target / "rag_evaluation.json", rag_result)
    write_json(target / "judge_calibration.json", calibration)
    write_json(
        target / "run_manifest.json",
        {
            "schema_version": "1.1",
            "run_metadata": metadata,
            "artifacts": [
                "index.html",
                "report.md",
                "rag_evaluation.json",
                "judge_calibration.json",
                "rag_predictions.jsonl",
                "judge_prompt_preview.md",
                "summary.json",
            ],
        },
    )
    (target / "index.html").write_text(
        _html_report(rag_result, calibration, metadata),
        encoding="utf-8",
    )
    (target / "report.md").write_text(
        _markdown_report(rag_result, calibration, metadata),
        encoding="utf-8",
    )
    return {
        "html": str((target / "index.html").resolve()),
        "markdown": str((target / "report.md").resolve()),
        "rag_json": str((target / "rag_evaluation.json").resolve()),
        "judge_json": str((target / "judge_calibration.json").resolve()),
    }
