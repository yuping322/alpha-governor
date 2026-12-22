"""Unit & Red-Team Regression Tests for Alpha-Governor v10 (All 16 Empirical Upgrades)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.allocator.v10_governor import (
    AlphaGovernorV10,
    BinaryGateRule,
    BoundedRegimeTilter,
    ContinuousAvoidGateRule,
    V10GovernorConfig,
    bounded_rank_percentile,
)
from alpha_governor.clustering.residualizer import (
    WardClusterResidualizer,
    WardResidualizerConfig,
)
from alpha_governor.portfolio.v10_multi_horizon import (
    DualHorizonStaggeredExecutor,
    V10SleeveConfig,
    select_capped_buffered_basket,
)


def test_fix14_bounded_rank_percentile_blocks_extreme_outlier_hijack() -> None:
    """Bounded [0, 1] rank-percentile blending prevents a single extreme outlier from hijacking Top-1."""
    s1 = pd.Series({"A": 1000.0, "B": 2.0, "C": 1.0, "D": 0.0})
    s2 = pd.Series({"A": -5.0, "B": 3.0, "C": 2.0, "D": 1.0})
    r1 = bounded_rank_percentile(s1)
    r2 = bounded_rank_percentile(s2)
    blend = 0.5 * r1 + 0.5 * r2
    # B (ranks 0.75 & 1.0 -> 0.875) beats extreme outlier A (ranks 1.0 & 0.25 -> 0.625)
    assert blend["B"] > blend["A"]
    assert float(blend.max()) <= 1.0 and float(blend.min()) >= 0.0


def test_fix10_bounded_regime_tilter_never_hard_switches() -> None:
    """Vol x SHIBOR regime tilt stays strictly inside [0.70, 1.30] and sums to 1.0."""
    tilter = BoundedRegimeTilter(0.70, 1.30)
    base = {"cluster_neut_overnight_60d": 0.50, "margin_bal_chg_10d": 0.50}

    # Extreme High-Vol + Loose SHIBOR favors margin, but overnight never drops to 0
    w_hi = tilter.compute_multipliers(base, mkt_vol_z=5.0, shibor_z=-5.0)
    assert pytest.approx(sum(w_hi.values()), abs=1e-9) == 1.0
    assert w_hi["margin_bal_chg_10d"] > w_hi["cluster_neut_overnight_60d"]
    assert w_hi["cluster_neut_overnight_60d"] >= 0.30

    # Extreme Low-Vol + Tight SHIBOR favors overnight
    w_lo = tilter.compute_multipliers(base, mkt_vol_z=-5.0, shibor_z=5.0)
    assert pytest.approx(sum(w_lo.values()), abs=1e-9) == 1.0
    assert w_lo["cluster_neut_overnight_60d"] > w_lo["margin_bal_chg_10d"]
    assert w_lo["margin_bal_chg_10d"] >= 0.30


def test_fix1_and_fix16_two_stage_governor_excludes_risk_tails() -> None:
    """Stage-1 binary + continuous gates remove flagged stocks before Stage-2 bounded ranking."""
    syms = [f"S{i:03d}" for i in range(40)]
    alpha_inputs = {
        "cluster_neut_overnight_60d": pd.Series(np.linspace(0.0, 1.0, 40), index=syms),
        "margin_bal_chg_10d": pd.Series(np.linspace(0.0, 1.0, 40), index=syms),
    }
    # Top-ranked stock S039 has 3 blown limit-ups -> must be excluded by Stage-1 binary gate!
    blown = pd.Series(0.0, index=syms)
    blown["S039"] = 3.0
    cdist = pd.Series(np.linspace(0.0, 1.0, 40), index=syms)  # top 15% = S034..S039

    gov = AlphaGovernorV10(
        V10GovernorConfig(
            pool_archetype="ZZ500",
            continuous_avoid_gates=(ContinuousAvoidGateRule("cluster_dist_to_centroid_60d", drop_pct=0.10, drop_high_tail=True),),
            binary_avoid_gates=(BinaryGateRule("touch_limit_up_open_20d", threshold=2.0, op=">="),),
        )
    )
    scores, weights, excl = gov.score_cross_section(
        alpha_inputs,
        gate_inputs={"touch_limit_up_open_20d": blown, "cluster_dist_to_centroid_60d": cdist},
    )
    assert bool(excl["S039"]) is True
    assert np.isnan(scores["S039"])
    assert scores.dropna().max() <= 1.0
    assert pytest.approx(sum(weights.values()), abs=1e-9) == 1.0


def test_fix9_fix13_fix15_dual_horizon_staggered_executor_and_sector_cap() -> None:
    """Half-life-adaptive buffer + 20% hard sector cap + multi-tranche staggered execution."""
    fast_cfg = V10SleeveConfig(name="fast_20d", horizon_days=20, n_tranches=4, top_k=10, factor_half_life_days=6.0, industry_cap=0.20)
    slow_cfg = V10SleeveConfig(name="slow_40d", horizon_days=40, n_tranches=2, top_k=10, factor_half_life_days=48.0, industry_cap=0.20)
    assert fast_cfg.sell_buffer_pct == 0.0
    assert slow_cfg.sell_buffer_pct == 0.40

    syms = [f"S{i:03d}" for i in range(50)]
    ind_map = {s: f"IND_{i % 6}" for i, s in enumerate(syms)}
    scores = pd.Series(np.linspace(0.0, 1.0, 50), index=syms)

    # Check hard 20% sector cap (max 2 stocks per sector in Top-10)
    w = select_capped_buffered_basket(scores, {}, ind_map, top_k=10, sell_buffer_pct=0.0, industry_cap=0.20)
    assert len(w) == 10
    ind_wts: dict[str, float] = {}
    for sym, wt in w.items():
        ind_wts[ind_map[sym]] = ind_wts.get(ind_map[sym], 0.0) + wt
    assert max(ind_wts.values()) <= 0.20 + 1e-9

    # Check DualHorizonStaggeredExecutor deterministic stepping
    ex = DualHorizonStaggeredExecutor([(fast_cfg, 0.5), (slow_cfg, 0.5)])
    w0 = ex.step(0, {"fast_20d": scores, "slow_40d": scores}, ind_map)
    assert pytest.approx(sum(w0.values()), abs=1e-9) == 1.0
    w5 = ex.step(5, {"fast_20d": scores.iloc[::-1], "slow_40d": scores}, ind_map)
    assert pytest.approx(sum(w5.values()), abs=1e-9) == 1.0
    # Because slow_40d does not rebalance on day 5 and fast_20d only rotates 1/4 tranche, weights stay smooth
    assert len(w5) >= 10


def test_fix4_ward_cluster_residualizer_zero_mean_per_cluster() -> None:
    """WardClusterResidualizer produces zero-mean residuals inside each valid cluster."""
    res = WardClusterResidualizer(WardResidualizerConfig(min_group_size=3))
    raw = pd.Series({"A": 10.0, "B": 20.0, "C": 30.0, "D": 1.0, "E": 2.0, "F": 3.0})
    cmap = {"A": 0, "B": 0, "C": 0, "D": 1, "E": 1, "F": 1}
    out = res.residualize_cross_section(raw, cmap)
    assert pytest.approx(float(out[["A", "B", "C"]].mean()), abs=1e-9) == 0.0
    assert pytest.approx(float(out[["D", "E", "F"]].mean()), abs=1e-9) == 0.0
