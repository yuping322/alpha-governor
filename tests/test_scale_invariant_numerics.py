"""Regression tests for scale-invariant constant checks across clustering & overlay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_governor._numerics import is_constant_1d
from alpha_governor.clustering.residualizer import (
    WardClusterResidualizer,
    WardResidualizerConfig,
)
from alpha_governor.clustering.stock_cluster import _rank_zscore_series
from alpha_governor.portfolio.execution_overlay import ExecutionOverlay1d


def test_is_constant_1d_scale_invariance() -> None:
    assert is_constant_1d([]) is True
    assert is_constant_1d([42.0]) is True
    assert is_constant_1d([5.0, 5.0, 5.0]) is True
    assert is_constant_1d([np.nan, np.inf, -np.inf, 1.0]) is True

    # Small-scale non-constant signal (previously killed by hardcoded 1e-12)
    small = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * 1e-13
    assert is_constant_1d(small) is False

    # Large-magnitude constant plus float64-level jitter (std ~ 1e-6 <= 1e-15 * 1e10)
    large_const = 1e10 + np.array([-2e-6, -1e-6, 0.0, 1e-6, 2e-6])
    assert is_constant_1d(large_const) is True

    # Genuine variation at 1e10 scale
    large_signal = 1e10 + np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    assert is_constant_1d(large_signal) is False


def test_residualizer_scale_invariance_and_inf_safety() -> None:
    cfg = WardResidualizerConfig(min_group_size=5, standardize_within_cluster=True)
    res = WardClusterResidualizer(cfg)
    syms = [f"S{i}" for i in range(6)]
    cmap = {s: "C0" for s in syms[:5]}

    # 1. Small-scale non-constant cluster should standardize to unit std, not ~1e-13
    small_scores = pd.Series([1e-13, 2e-13, 3e-13, 4e-13, 5e-13, 6e-13], index=syms)
    out_small = res.residualize_cross_section(small_scores, cmap)
    assert np.isclose(float(out_small.iloc[:5].std(ddof=1)), 1.0, atol=1e-9)
    assert np.isfinite(out_small).all()

    # 2. Large-scale numerically constant cluster must not amplify float jitter to O(1)
    jitter = np.array([-2e-6, -1e-6, 0.0, 1e-6, 2e-6])
    large_scores = pd.Series(
        [1e10 + float(j) for j in jitter] + [1e10 + 5.0],
        index=syms,
    )
    out_large = res.residualize_cross_section(large_scores, cmap)
    assert np.allclose(out_large.iloc[:5].to_numpy(), 0.0, atol=1e-12)

    # 3. +/-inf entries are excluded cleanly without RuntimeWarning
    inf_scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, np.inf], index=syms)
    out_inf = res.residualize_cross_section(inf_scores, cmap)
    assert np.isnan(out_inf.loc["S5"])
    assert np.isclose(float(out_inf.iloc[:5].std(ddof=1)), 1.0, atol=1e-9)


def test_rank_zscore_series_scale_invariance_and_inf_safety() -> None:
    syms = [f"S{i}" for i in range(5)]

    # Large-magnitude constant + float jitter must yield all zeros, not fake rank spread
    large_const = pd.Series(
        1e10 + np.array([-2e-6, -1e-6, 0.0, 1e-6, 2e-6]),
        index=syms,
    )
    z_const = _rank_zscore_series(large_const)
    assert np.allclose(z_const.to_numpy(), 0.0, atol=1e-12)

    # Small-scale non-constant signal yields unit-std rank z-scores
    small = pd.Series([1e-13, 2e-13, 3e-13, 4e-13, 5e-13], index=syms)
    z_small = _rank_zscore_series(small)
    assert np.isclose(float(z_small.std(ddof=0)), 1.0, atol=1e-9)
    assert z_small.iloc[0] < z_small.iloc[-1]

    # +/-inf values are ignored cleanly
    with_inf = pd.Series([1.0, 2.0, 3.0, np.inf, -np.inf], index=syms)
    z_inf = _rank_zscore_series(with_inf)
    assert z_inf.loc["S3"] == 0.0
    assert z_inf.loc["S4"] == 0.0
    assert z_inf.loc["S0"] < z_inf.loc["S2"]


def test_execution_overlay_scale_invariance() -> None:
    overlay = ExecutionOverlay1d(overlay_weight=0.15, veto_bottom_pct=0.0)
    syms = [f"S{i}" for i in range(5)]
    sf01 = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5], index=syms)

    # 1. Small-scale base_alpha: adjustment must stay proportional to base_std (~1e-13),
    #    not jump to base_std=1.0 and overwhelm base_alpha by 11 orders of magnitude.
    small_base = pd.Series([1e-13, 2e-13, 3e-13, 4e-13, 5e-13], index=syms)
    adj_small, vetoed = overlay.adjust_buy_scores(small_base, sf01, existing_holdings=None)
    assert vetoed == set()
    max_delta = float((adj_small - small_base).abs().max())
    assert max_delta < 1e-12
    assert max_delta > 0.0

    # 2. Large-magnitude numerically constant base_alpha: falls back to base_std=1.0
    #    so SF01 tie-breaking remains effective at 1e10 scale.
    large_const = pd.Series(
        1e10 + np.array([-2e-6, -1e-6, 0.0, 1e-6, 2e-6]),
        index=syms,
    )
    adj_large, _ = overlay.adjust_buy_scores(large_const, sf01, existing_holdings=None)
    assert float(adj_large.loc["S4"]) > float(adj_large.loc["S0"])
