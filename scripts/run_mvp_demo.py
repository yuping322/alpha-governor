#!/usr/bin/env python3
"""One-click end-to-end MVP Demo runner for Alpha Governor."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

# Ensure /tmp/alpha-governor/src is importable even without an editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpha_governor.backtest import BacktestConfig, ReplayResult, RollingReplayEngine
from alpha_governor.data import DataSnapshot, generate_synthetic_panel
from alpha_governor.evaluation import compute_cross_sectional_corr, find_redundant_pairs
from alpha_governor.factors.registry import FactorRegistry
from alpha_governor.reporting.audit_report import generate_audit_report


def _fmt_pct(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val * 100:+.2f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:.{digits}f}"


def _print_correlation_summary(
    corr_matrix,
    redundant_pairs: list[tuple[str, str, float]],
    threshold: float = 0.35,
) -> None:
    vals = corr_matrix.to_numpy(dtype=float)
    n = min(vals.shape[0], vals.shape[1])
    triu_i, triu_j = np.triu_indices(n, k=1)
    off_diag = vals[triu_i, triu_j]
    finite = off_diag[np.isfinite(off_diag)]

    print("\n=== Cross-Sectional Super-Factor Correlation Summary ===")
    if finite.size == 0:
        print("No valid off-diagonal correlation pairs available.")
        return

    abs_vals = np.abs(finite)
    print(f"Super-Factors : {n} ({finite.size} unique pairs)")
    print(f"Mean |corr|   : {float(np.mean(abs_vals)):.3f}")
    print(f"Median |corr| : {float(np.median(abs_vals)):.3f}")
    print(f"Max |corr|    : {float(np.max(abs_vals)):.3f}")
    print(f"Range         : [{float(np.min(finite)):+.3f}, {float(np.max(finite)):+.3f}]")

    if redundant_pairs:
        print(f"Redundant pairs (|corr| > {threshold:.2f}): {len(redundant_pairs)}")
        for fa, fb, corr in redundant_pairs:
            print(f"  - {fa} <-> {fb}: {corr:+.3f}")
    else:
        print(f"Redundant pairs (|corr| > {threshold:.2f}): 0 (all pairs orthogonal)")


def _print_comparison_table(results: dict[str, ReplayResult]) -> None:
    print("\n=== Strict PIT 3-Mode Replay Comparison ===")
    headers = [
        ("Mode", 18, "<"),
        ("Gross Ann", 11, ">"),
        ("Net Ann", 11, ">"),
        ("Ann Vol", 10, ">"),
        ("Sharpe", 8, ">"),
        ("Max DD", 10, ">"),
        ("Calmar", 8, ">"),
        ("Ann TO", 9, ">"),
        ("Cost Drag", 11, ">"),
    ]
    header_line = " | ".join(f"{name:{align}{width}}" for name, width, align in headers)
    sep_line = "-+-".join("-" * width for _, width, _ in headers)
    print(header_line)
    print(sep_line)

    ordered = [
        m for m in ("benchmark_0", "dynamic_raw", "dynamic_governed") if m in results
    ] + [m for m in results if m not in ("benchmark_0", "dynamic_raw", "dynamic_governed")]

    for mode in ordered:
        m = results[mode].summary_metrics
        row = [
            f"{mode:<18}",
            f"{_fmt_pct(m.get('annualized_gross_return')):>11}",
            f"{_fmt_pct(m.get('annualized_net_return')):>11}",
            f"{_fmt_pct(m.get('annualized_volatility')):>10}",
            f"{_fmt_num(m.get('sharpe_ratio')):>8}",
            f"{_fmt_pct(m.get('max_drawdown')):>10}",
            f"{_fmt_num(m.get('calmar_ratio')):>8}",
            f"{_fmt_num(m.get('annualized_turnover')) + 'x':>9}",
            f"{_fmt_pct(m.get('annualized_cost_drag')):>11}",
        ]
        print(" | ".join(row))


def main() -> dict[str, Any]:
    print("Alpha Governor MVP Demo: generating synthetic A-share panel (80 stocks x 420 days)...")
    panel = generate_synthetic_panel(n_stocks=80, n_days=420, seed=42)
    snapshot = DataSnapshot(panel)

    registry = FactorRegistry()
    super_df, member_df = registry.compute_super_factors(snapshot.panel)
    sf_ids = registry.get_super_factor_ids()
    print(
        f"Computed {len(sf_ids)} Super-Factors ({sf_ids[0]}..{sf_ids[-1]}) "
        f"from {member_df.shape[1]} member factors across {len(snapshot.dates)} trading days."
    )

    corr_matrix = compute_cross_sectional_corr(super_df)
    redundant_pairs = [
        pair
        for pair in find_redundant_pairs(corr_matrix, threshold=0.35)
        if abs(pair[2]) > 0.35
    ]
    _print_correlation_summary(corr_matrix, redundant_pairs, threshold=0.35)

    engine = RollingReplayEngine(
        config=BacktestConfig(),
        group_meta=registry.get_group_metadata(),
    )
    results = engine.run_all(
        snapshot=snapshot,
        super_df=super_df,
        modes=("benchmark_0", "dynamic_raw", "dynamic_governed"),
    )

    output_dir = REPO_ROOT / "output"
    summary = generate_audit_report(
        results=results,
        corr_matrix=corr_matrix,
        redundant_pairs=redundant_pairs,
        output_dir=str(output_dir),
    )

    _print_comparison_table(results)

    verdict = summary.get("section_6_4_verdict", {})
    print(f"\nSection 6.4 Verdict : {verdict.get('verdict', 'N/A')}")
    if verdict.get("reason"):
        print(f"Reason              : {verdict['reason']}")
    print(f"Audit Report (MD)   : {summary.get('report_path')}")
    print(f"Audit Summary (JSON): {summary.get('summary_path')}")
    return summary


if __name__ == "__main__":
    main()
