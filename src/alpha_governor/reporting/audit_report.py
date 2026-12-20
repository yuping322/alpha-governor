"""Executive Chinese audit report and JSON summary generator for Alpha Governor."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_governor.backtest.rolling_replay import ReplayResult

_MODE_LABELS: dict[str, str] = {
    "benchmark_0": "Benchmark-0（固定等权基线 / 无缓冲 / 单批次）",
    "dynamic_raw": "Dynamic-Raw（动态调权 / 无缓冲 / 单批次）",
    "dynamic_governed": "Dynamic-Governed（动态调权 / 非对称缓冲 / 3批次 / SF01叠加）",
}


def _clean_float(val: Any) -> float | None:
    """Convert numeric value to finite float or None for clean JSON serialization."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100:.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_bps(val: float | None, digits: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 10000:.{digits}f} bps"


def _summarize_correlation(
    corr_matrix: pd.DataFrame | None,
    redundant_pairs: Sequence[Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute off-diagonal inter-group correlation statistics and normalize redundant pairs."""
    normalized_pairs: list[dict[str, Any]] = []
    for item in redundant_pairs or []:
        if isinstance(item, Mapping):
            fa = str(item.get("factor_a", item.get("group_a", "")))
            fb = str(item.get("factor_b", item.get("group_b", "")))
            c = _clean_float(item.get("corr", item.get("correlation")))
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            fa, fb, c = str(item[0]), str(item[1]), _clean_float(item[2])
        else:
            continue
        normalized_pairs.append({"factor_a": fa, "factor_b": fb, "corr": c})

    if corr_matrix is None or corr_matrix.empty:
        return (
            {
                "n_factors": 0,
                "n_pairs": 0,
                "mean_abs_corr": None,
                "median_abs_corr": None,
                "max_abs_corr": None,
                "min_corr": None,
                "max_corr": None,
                "redundant_pair_count": len(normalized_pairs),
                "redundant_pair_ratio": None,
            },
            normalized_pairs,
        )

    vals = corr_matrix.to_numpy(dtype=float)
    n = min(vals.shape[0], vals.shape[1])
    triu_i, triu_j = np.triu_indices(n, k=1)
    off_diag = vals[triu_i, triu_j]
    finite = off_diag[np.isfinite(off_diag)]

    if finite.size == 0:
        stats = {
            "n_factors": int(n),
            "n_pairs": 0,
            "mean_abs_corr": None,
            "median_abs_corr": None,
            "max_abs_corr": None,
            "min_corr": None,
            "max_corr": None,
            "redundant_pair_count": len(normalized_pairs),
            "redundant_pair_ratio": None,
        }
    else:
        abs_vals = np.abs(finite)
        stats = {
            "n_factors": int(n),
            "n_pairs": int(finite.size),
            "mean_abs_corr": float(np.mean(abs_vals)),
            "median_abs_corr": float(np.median(abs_vals)),
            "max_abs_corr": float(np.max(abs_vals)),
            "min_corr": float(np.min(finite)),
            "max_corr": float(np.max(finite)),
            "redundant_pair_count": len(normalized_pairs),
            "redundant_pair_ratio": float(len(normalized_pairs) / finite.size),
        }

    return stats, normalized_pairs


def _summarize_lifecycle(results: Mapping[str, ReplayResult]) -> dict[str, Any]:
    """Summarize lifecycle state transitions across replay modes."""
    per_mode: dict[str, dict[str, Any]] = {}
    for mode_name, res in results.items():
        history = res.lifecycle_history
        if isinstance(history, pd.DataFrame):
            records = history.to_dict(orient="records")
        elif isinstance(history, list):
            records = [r for r in history if isinstance(r, Mapping)]
        else:
            records = []

        path_counts: Counter[str] = Counter()
        reason_counts: Counter[str] = Counter()
        group_counts: Counter[str] = Counter()

        for rec in records:
            frm = str(rec.get("from_state", "?"))
            to = str(rec.get("to_state", "?"))
            path_counts[f"{frm} -> {to}"] += 1
            reason_counts[str(rec.get("reason", "unknown"))] += 1
            group_counts[str(rec.get("group", "unknown"))] += 1

        per_mode[mode_name] = {
            "total_transitions": len(records),
            "transition_paths": dict(path_counts.most_common()),
            "reasons": dict(reason_counts.most_common()),
            "top_transitioning_groups": dict(group_counts.most_common(10)),
            "recent_events": [
                {
                    "asof_date": str(r.get("asof_date", "")),
                    "group": str(r.get("group", "")),
                    "from_state": str(r.get("from_state", "")),
                    "to_state": str(r.get("to_state", "")),
                    "icir": _clean_float(r.get("icir")),
                    "reason": str(r.get("reason", "")),
                }
                for r in records[-10:]
            ],
        }
    return per_mode


def _evaluate_section_6_4_verdict(
    results: Mapping[str, ReplayResult],
) -> dict[str, Any]:
    """Evaluate §6.4 negation test: did ``dynamic_governed`` beat ``benchmark_0`` net of costs?"""
    if "benchmark_0" not in results or "dynamic_governed" not in results:
        return {
            "evaluable": False,
            "verdict": "INCOMPLETE",
            "passed": False,
            "reason": "缺少 benchmark_0 或 dynamic_governed 回测结果，无法执行 §6.4 否决检验。",
        }

    b = results["benchmark_0"].summary_metrics
    g = results["dynamic_governed"].summary_metrics

    b_net = float(b.get("annualized_net_return", 0.0))
    g_net = float(g.get("annualized_net_return", 0.0))
    b_sharpe = float(b.get("sharpe_ratio", 0.0))
    g_sharpe = float(g.get("sharpe_ratio", 0.0))
    b_mdd = float(b.get("max_drawdown", 0.0))
    g_mdd = float(g.get("max_drawdown", 0.0))
    b_to = float(b.get("annualized_turnover", 0.0))
    g_to = float(g.get("annualized_turnover", 0.0))
    b_drag = float(b.get("annualized_cost_drag", 0.0))
    g_drag = float(g.get("annualized_cost_drag", 0.0))

    net_return_spread = g_net - b_net
    sharpe_spread = g_sharpe - b_sharpe
    mdd_improvement = abs(b_mdd) - abs(g_mdd)
    turnover_reduction = b_to - g_to
    cost_drag_saved = b_drag - g_drag

    beat_net_return = net_return_spread > 0.0
    beat_sharpe = sharpe_spread > 0.0
    reduced_turnover = turnover_reduction > 0.0
    reduced_drawdown = mdd_improvement >= 0.0

    # Strict §6.4 gate: governed strategy must beat Benchmark-0 net of costs on both return and Sharpe.
    passed = beat_net_return and beat_sharpe
    if passed:
        verdict = "PASS"
        reason = (
            f"dynamic_governed 扣费后净年化收益超越 benchmark_0 "
            f"{net_return_spread * 100:+.2f}%（夏普差 {sharpe_spread:+.2f}），"
            f"年化单边换手变化 {-turnover_reduction:+.2f}x，通过 §6.4 否决检验。"
        )
    elif beat_net_return and not beat_sharpe:
        verdict = "REJECT"
        reason = (
            f"dynamic_governed 扣费后净年化收益虽高于 benchmark_0（{net_return_spread * 100:+.2f}%），"
            f"但风险调整后夏普比率未超越基线（{sharpe_spread:+.2f}），未通过 §6.4 严格检验。"
        )
    elif not beat_net_return and beat_sharpe:
        verdict = "REJECT"
        reason = (
            f"dynamic_governed 夏普比率虽高于 benchmark_0（{sharpe_spread:+.2f}），"
            f"但扣费后净年化收益落后基线（{net_return_spread * 100:+.2f}%），未通过 §6.4 严格检验。"
        )
    else:
        verdict = "REJECT"
        reason = (
            f"dynamic_governed 扣费后净年化收益（{net_return_spread * 100:+.2f}%）"
            f"与夏普比率（{sharpe_spread:+.2f}）均未超越 benchmark_0，触发 §6.4 否决红线。"
        )

    return {
        "evaluable": True,
        "verdict": verdict,
        "passed": passed,
        "beat_net_return": beat_net_return,
        "beat_sharpe": beat_sharpe,
        "reduced_turnover": reduced_turnover,
        "reduced_drawdown": reduced_drawdown,
        "net_return_spread": net_return_spread,
        "sharpe_spread": sharpe_spread,
        "mdd_improvement": mdd_improvement,
        "turnover_reduction": turnover_reduction,
        "cost_drag_saved": cost_drag_saved,
        "reason": reason,
    }


def _extract_date_span(results: Mapping[str, ReplayResult]) -> dict[str, Any]:
    """Extract common evaluation date span from replay results."""
    for res in results.values():
        if res.daily_net_returns is not None and not res.daily_net_returns.empty:
            idx = res.daily_net_returns.index
            return {
                "start_date": str(pd.Timestamp(idx[0]).date()),
                "end_date": str(pd.Timestamp(idx[-1]).date()),
                "n_trading_days": int(len(idx)),
            }
    return {"start_date": None, "end_date": None, "n_trading_days": 0}


def generate_audit_report(
    results: dict[str, ReplayResult],
    corr_matrix: pd.DataFrame,
    redundant_pairs: list,
    output_dir: str,
) -> dict[str, Any]:
    """Generate executive Chinese ``audit_report.md`` and ``audit_summary.json``.

    Parameters
    ----------
    results : dict[str, ReplayResult]
        Mapping of mode name (e.g. ``benchmark_0``, ``dynamic_raw``,
        ``dynamic_governed``) to ``ReplayResult``.
    corr_matrix : pd.DataFrame
        Cross-sectional inter-group correlation matrix.
    redundant_pairs : list
        Redundant factor pairs (e.g. from ``find_redundant_pairs``).
    output_dir : str
        Directory where ``audit_report.md`` and ``audit_summary.json`` are written.

    Returns
    -------
    dict[str, Any]
        Structured audit summary dictionary (also persisted as ``audit_summary.json``).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ordered_modes = [
        m for m in ("benchmark_0", "dynamic_raw", "dynamic_governed") if m in results
    ] + [m for m in results if m not in ("benchmark_0", "dynamic_raw", "dynamic_governed")]

    date_span = _extract_date_span(results)
    corr_stats, norm_pairs = _summarize_correlation(corr_matrix, redundant_pairs)
    lifecycle_summary = _summarize_lifecycle(results)
    verdict = _evaluate_section_6_4_verdict(results)

    mode_metrics: dict[str, dict[str, float | None]] = {}
    for mode in ordered_modes:
        mode_metrics[mode] = {
            k: _clean_float(v) for k, v in results[mode].summary_metrics.items()
        }

    # Build clean Chinese executive Markdown report.
    lines: list[str] = [
        "# Alpha Governor 严格 PIT 滚动回测审计报告",
        "",
        f"- **回测区间**：`{date_span['start_date']}` 至 `{date_span['end_date']}`（共 `{date_span['n_trading_days']}` 个交易日）",
        f"- **对比模式**：{', '.join(f'`{m}`' for m in ordered_modes)}",
        f"- **§6.4 否决检验结论**：**{verdict['verdict']}**（{verdict['reason']}）",
        "",
        "## 1. 三模式核心绩效对比（同样本严格 PIT）",
        "",
        "| 模式 | 毛年化收益 | 净年化收益 | 年化波动率 | 净夏普 | 最大回撤 | 卡玛比率 | 年化单边换手 | 年化成本拖累 | 累计成本拖累 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode in ordered_modes:
        m = mode_metrics[mode]
        label = _MODE_LABELS.get(mode, mode)
        lines.append(
            f"| {label} "
            f"| {_fmt_pct(m.get('annualized_gross_return'))} "
            f"| {_fmt_pct(m.get('annualized_net_return'))} "
            f"| {_fmt_pct(m.get('annualized_volatility'))} "
            f"| {_fmt_num(m.get('sharpe_ratio'))} "
            f"| {_fmt_pct(m.get('max_drawdown'))} "
            f"| {_fmt_num(m.get('calmar_ratio'))} "
            f"| {_fmt_num(m.get('annualized_turnover'))}x "
            f"| {_fmt_pct(m.get('annualized_cost_drag'))} "
            f"| {_fmt_pct(m.get('total_cost_drag'))} |"
        )

    lines.extend(
        [
            "",
            "## 2. 因子组间相关性与冗余度诊断",
            "",
            f"- **评估因子组数**：`{corr_stats['n_factors']}`（有效组对总数：`{corr_stats['n_pairs']}`）",
            f"- **组间绝对相关性均值 / 中位数**：`{_fmt_num(corr_stats['mean_abs_corr'], 3)}` / `{_fmt_num(corr_stats['median_abs_corr'], 3)}`",
            f"- **最大绝对相关性**：`{_fmt_num(corr_stats['max_abs_corr'], 3)}`（相关系数区间：`[{_fmt_num(corr_stats['min_corr'], 3)}, {_fmt_num(corr_stats['max_corr'], 3)}]`）",
            f"- **高冗余因子对数量**：`{corr_stats['redundant_pair_count']}`（占比：`{_fmt_pct(corr_stats['redundant_pair_ratio'])}`）",
            "",
        ]
    )

    if norm_pairs:
        lines.extend(
            [
                "| 因子组 A | 因子组 B | 平均截面秩相关系数 |",
                "| :--- | :--- | :---: |",
            ]
        )
        for pair in norm_pairs:
            lines.append(
                f"| `{pair['factor_a']}` | `{pair['factor_b']}` | {_fmt_num(pair['corr'], 3)} |"
            )
    else:
        lines.append("未检出超过阈值的高冗余因子对，各超级因子组保持良好正交性。")

    lines.extend(
        [
            "",
            "## 3. 因子生命周期状态变迁摘要",
            "",
        ]
    )

    for mode in ordered_modes:
        lc = lifecycle_summary[mode]
        lines.append(
            f"- **`{mode}`**：共发生 `{lc['total_transitions']}` 次状态迁移"
            + (
                "，主要路径："
                + "、".join(
                    f"`{path}` ({cnt}次)"
                    for path, cnt in list(lc["transition_paths"].items())[:5]
                )
                if lc["transition_paths"]
                else "（无状态切换）"
            )
        )

    governed_events = lifecycle_summary.get("dynamic_governed", {}).get(
        "recent_events", []
    )
    if governed_events:
        lines.extend(
            [
                "",
                "### `dynamic_governed` 最近状态迁移记录（最多 10 条）",
                "",
                "| 日期 | 因子组 | 原状态 | 新状态 | OOS ICIR | 触发原因 |",
                "| :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for ev in governed_events:
            lines.append(
                f"| `{ev['asof_date']}` | `{ev['group']}` | `{ev['from_state']}` "
                f"| `{ev['to_state']}` | {_fmt_num(ev['icir'], 3)} | `{ev['reason']}` |"
            )

    lines.extend(
        [
            "",
            "## 4. §6.4 否决检验结论（Negation Verdict）",
            "",
        ]
    )

    if verdict["evaluable"]:
        status_cn = "通过（PASS）" if verdict["passed"] else "否决（REJECT）"
        lines.extend(
            [
                f"- **最终判定**：**{status_cn}**",
                f"- **净年化超额收益（`dynamic_governed` vs `benchmark_0`）**：`{_fmt_pct(verdict['net_return_spread'])}`（达标：`{'是' if verdict['beat_net_return'] else '否'}`）",
                f"- **净夏普比率提升**：`{_fmt_num(verdict['sharpe_spread'])}`（达标：`{'是' if verdict['beat_sharpe'] else '否'}`）",
                f"- **最大回撤改善**：`{_fmt_pct(verdict['mdd_improvement'])}`（正值表示回撤收窄）",
                f"- **年化单边换手降幅**：`{_fmt_num(verdict['turnover_reduction'])}x`（年化节省交易成本：`{_fmt_bps(verdict['cost_drag_saved'])}`）",
                f"- **诊断说明**：{verdict['reason']}",
            ]
        )
    else:
        lines.append(f"- **状态**：{verdict['reason']}")

    report_path = out_path / "audit_report.md"
    summary_path = out_path / "audit_summary.json"

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_payload: dict[str, Any] = {
        "date_span": date_span,
        "modes": mode_metrics,
        "correlation_stats": corr_stats,
        "redundant_pairs": norm_pairs,
        "lifecycle_summary": lifecycle_summary,
        "section_6_4_verdict": verdict,
        "report_path": str(report_path),
        "summary_path": str(summary_path),
    }

    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return summary_payload
