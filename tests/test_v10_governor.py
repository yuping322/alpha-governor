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
from alpha_governor.evaluation.v10_admission import (
    detect_zero_inflation,
    evaluate_v10_admission,
)
from alpha_governor.portfolio.v10_multi_horizon import (
    DualHorizonStaggeredExecutor,
    V10SleeveConfig,
    select_capped_buffered_basket,
)


def _make_synthetic_panel(
    n_dates: int = 24,
    n_syms: int = 120,
    signal_strength: float = 0.08,
    zero_inflate: bool = False,
    illiquid_top: bool = False,
    crowded_industry_top: bool = False,
) -> dict[str, object]:
    """Deterministic (0 RNG) synthetic panel for testing v10 admission gates."""
    dates = pd.bdate_range("2025-01-02", periods=n_dates, freq="20B")
    syms = [f"S{i:04d}" for i in range(n_syms)]
    idx_grid = np.arange(n_syms, dtype=np.float64)

    f_mat = np.zeros((n_dates, n_syms), dtype=np.float64)
    r_mat = np.zeros((n_dates, n_syms), dtype=np.float64)
    adv_mat = np.full((n_dates, n_syms), 2e8, dtype=np.float64)

    for t in range(n_dates):
        # Deterministic orthogonal wave across stocks
        phase = (idx_grid + t * 17.0) % n_syms
        sig = (phase / n_syms) - 0.5
        if zero_inflate:
            # 80% zeros, 20% bad event spikes
            raw = np.where(phase >= 0.80 * n_syms, 2.0, 0.0)
            f_mat[t] = raw
            r_mat[t] = -0.04 * (raw > 0) + (0.015 + 0.025 * (t % 4)) * np.sin(idx_grid * 0.7 + t * 1.3)
        else:
            f_mat[t] = sig
            r_mat[t] = signal_strength * sig + 0.015 * np.cos(idx_grid * 1.3 + t * 2.1)
        if illiquid_top:
            # Make top-20% picks have 0.3x median ADV20
            adv_mat[t] = np.where(sig > 0.30, 5e7, 2e8)

    ind_map = {s: f"IND_{i % 10}" for i, s in enumerate(syms)}
    if crowded_industry_top:
        # Force all high-signal stocks on every date into IND_0? Use static signal
        for t in range(n_dates):
            sig_s = (idx_grid / n_syms) - 0.5
            f_mat[t] = sig_s
            r_mat[t] = signal_strength * sig_s + 0.01 * np.cos(idx_grid * 1.1 + t)
        ind_map = {s: ("IND_CROWD" if i >= int(0.75 * n_syms) else f"IND_{i % 10}") for i, s in enumerate(syms)}

    f_df = pd.DataFrame(f_mat, index=dates, columns=syms)
    r_df = pd.DataFrame(r_mat, index=dates, columns=syms)
    adv_df = pd.DataFrame(adv_mat, index=dates, columns=syms)
    mask = pd.DataFrame(True, index=dates, columns=syms)
    return {"f": f_df, "r": r_df, "adv": adv_df, "mask": mask, "ind_map": ind_map}


def test_fix16_zero_inflated_event_auto_routing() -> None:
    """Zero-inflated event factor (>50% zeros) must route to BINARY_EVENT_GATE, not continuous quantile."""
    syn = _make_synthetic_panel(zero_inflate=True)
    assert detect_zero_inflation(syn["f"]) > 0.70
    verdict = evaluate_v10_admission(
        factor_id="touch_limit_up_open_20d",
        pool_id="FullA_Liquid",
        factor_reb=syn["f"],
        fwd_ret_reb=syn["r"],
        pool_mask=syn["mask"],
        adv20_reb=syn["adv"],
        ind_map=syn["ind_map"],
    )
    assert verdict.track == "BINARY_EVENT_GATE"
    assert verdict.avoid_net15 > 0.01


def test_fix11_liquidity_capacity_squeeze_rejected() -> None:
    """Factor whose Top-20% packs into illiquid tail (<0.70x pool ADV20) must fail LONG_ALPHA."""
    syn = _make_synthetic_panel(illiquid_top=True)
    verdict = evaluate_v10_admission(
        factor_id="illiquid_trap",
        pool_id="FullA_Liquid",
        factor_reb=syn["f"],
        fwd_ret_reb=syn["r"],
        pool_mask=syn["mask"],
        adv20_reb=syn["adv"],
        ind_map=syn["ind_map"],
    )
    assert verdict.top_q_adv_ratio < 0.70
    assert verdict.checks["top_q_adv_capacity"] is False
    assert verdict.track != "LONG_ALPHA" and verdict.track != "DUAL_TRACK"


def test_fix15_industry_crowding_audit_rejected() -> None:
    """Factor crowding Top-20% into a single industry (>18%) must fail industry_crowding check."""
    syn = _make_synthetic_panel(crowded_industry_top=True)
    verdict = evaluate_v10_admission(
        factor_id="sector_crowd_trap",
        pool_id="ZZ500",
        factor_reb=syn["f"],
        fwd_ret_reb=syn["r"],
        pool_mask=syn["mask"],
        adv20_reb=syn["adv"],
        ind_map=syn["ind_map"],
    )
    assert verdict.max_ind_wt_q5 > 0.50
    assert verdict.checks["industry_crowding"] is False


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
