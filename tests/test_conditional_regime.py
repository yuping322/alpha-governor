"""Unit tests for the C1-C6 Conditional Regime Admission Protocol and manifest export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor import (
    ConditionalRegimeConfig,
    evaluate_conditional_regime,
)


def _make_regime_series(n_days: int = 1200) -> pd.Series:
    """Create 5 distinct RISK_ON episodes (~300 active days) interleaved with NEUTRAL/RISK_OFF."""
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    labels = np.array(["NEUTRAL"] * n_days, dtype=object)
    # 5 distinct RISK_ON episodes of 60 days each
    for start in (40, 240, 480, 720, 960):
        labels[start : start + 60] = "RISK_ON"
    # 4 RISK_OFF episodes
    for start in (130, 360, 600, 840):
        labels[start : start + 60] = "RISK_OFF"
    return pd.Series(labels, index=dates)


def test_conditional_regime_admits_strong_specialist() -> None:
    rng = np.random.default_rng(42)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.002, 0.045, size=len(regimes)), index=regimes.index)
    ic.loc[regimes == "RISK_ON"] = rng.normal(0.032, 0.045, size=int((regimes == "RISK_ON").sum()))

    res = evaluate_conditional_regime(
        "cond_ro_strong",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=2000, random_seed=123),
    )
    assert res.admitted is True
    assert res.route == "CONDITIONAL_REGIME"
    assert res.regime_affinity == 1
    assert res.target_regimes == ("RISK_ON",)
    assert res.target_icir_oos >= 0.65
    assert res.interaction_tstat >= 2.50
    assert res.active_days == 300
    assert res.distinct_episodes == 5
    assert res.loeo_min_icir >= 0.40
    assert res.off_regime_mean_ic >= -0.015
    assert res.off_regime_floor_ic >= -0.040
    assert res.permutation_pvalue < 0.01
    assert all(g.passed for g in res.gates)


def test_conditional_regime_rejects_off_regime_blowup() -> None:
    rng = np.random.default_rng(42)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.0, 0.04, size=len(regimes)), index=regimes.index)
    ic.loc[regimes == "RISK_ON"] = rng.normal(0.035, 0.04, size=int((regimes == "RISK_ON").sum()))
    # Severe blow-up in RISK_OFF violates C4 off_regime_floor_ic >= -0.04
    ic.loc[regimes == "RISK_OFF"] = rng.normal(-0.07, 0.03, size=int((regimes == "RISK_OFF").sum()))

    res = evaluate_conditional_regime(
        "cond_ro_blowup",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=500, random_seed=123),
    )
    assert res.admitted is False
    assert res.route == "REJECT"
    gate_map = {g.name: g.passed for g in res.gates}
    assert gate_map["C4_off_regime_safety"] is False


def test_conditional_regime_rejects_single_episode_luck() -> None:
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2020-01-02", periods=800)
    labels = np.array(["NEUTRAL"] * 800, dtype=object)
    # Only 2 episodes (< min_distinct_episodes=4)
    labels[50:200] = "RISK_OFF"
    labels[400:550] = "RISK_OFF"
    regimes = pd.Series(labels, index=dates)
    ic = pd.Series(rng.normal(0.0, 0.04, size=800), index=dates)
    ic.loc[regimes == "RISK_OFF"] = rng.normal(0.03, 0.04, size=300)

    res = evaluate_conditional_regime(
        "cond_rf_two_episodes",
        ic,
        regimes,
        target_regimes=["RISK_OFF"],
        config=ConditionalRegimeConfig(permutation_trials=500),
    )
    assert res.admitted is False
    assert res.regime_affinity == -1
    gate_map = {g.name: g.passed for g in res.gates}
    assert gate_map["C3_episodes_and_loeo"] is False


def test_conditional_regime_rejects_pure_noise() -> None:
    rng = np.random.default_rng(2026)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.0, 0.05, size=len(regimes)), index=regimes.index)

    res = evaluate_conditional_regime(
        "cond_noise",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=500, random_seed=77),
    )
    assert res.admitted is False
    assert res.route == "REJECT"
    assert res.permutation_pvalue >= 0.01



def test_conditional_regime_to_dict_json_roundtrip() -> None:
    rng = np.random.default_rng(42)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.002, 0.045, size=len(regimes)), index=regimes.index)
    ic.loc[regimes == "RISK_ON"] = rng.normal(
        0.032, 0.045, size=int((regimes == "RISK_ON").sum())
    )
    res = evaluate_conditional_regime(
        "cond_json_test",
        ic,
        regimes,
        target_regimes=("RISK_ON",),
        config=ConditionalRegimeConfig(permutation_trials=500, random_seed=123),
    )
    payload = res.to_dict()
    assert payload["factor_name"] == "cond_json_test"
    assert payload["route"] == "CONDITIONAL_REGIME"
    assert payload["admitted"] is True
    assert payload["regime_affinity"] == 1
    assert len(payload["gates"]) == 6


def test_r2_conditional_nan_mask_lag_stress_and_horizon_scaling() -> None:
    t_len = 1500
    dates = pd.bdate_range("2018-01-02", periods=t_len)
    reg = pd.Series("NEUTRAL", index=dates)
    for start in (100, 350, 600, 900, 1200):
        reg.iloc[start : start + 60] = "RISK_ON"
    rng = np.random.default_rng(202)
    ic = pd.Series(rng.normal(0.0, 0.04, t_len), index=dates)
    for start in (100, 350, 600, 900, 1200):
        ic.iloc[start : start + 60] = 0.02 + rng.normal(0.0, 0.015, 60)
        # Mask post-episode crash days as NaN to try to bypass C5 lag stress
        ic.iloc[start + 60 : start + 68] = np.nan
    res_nan = evaluate_conditional_regime("COND_NAN_BYPASS", ic, reg, ["RISK_ON"])
    assert res_nan.admitted is False
    assert "C5_lag5_stress" in {g.name for g in res_nan.gates if not g.passed}

    # Verify horizon=20 properly scales ICIR by 1/sqrt(20)
    ic_clean = ic.fillna(0.0)
    r1 = evaluate_conditional_regime(
        "H1", ic_clean, reg, ["RISK_ON"], config=ConditionalRegimeConfig(horizon=1, permutation_trials=50)
    )
    r20 = evaluate_conditional_regime(
        "H20", ic_clean, reg, ["RISK_ON"], config=ConditionalRegimeConfig(horizon=20, permutation_trials=50)
    )
    assert r20.target_icir_oos == pytest.approx(r1.target_icir_oos / np.sqrt(20.0), rel=1e-6)

def test_r5_conditional_c2_enforces_horizon_hac_lags_and_rejects_inf() -> None:
    """5L + 5G: conditional C2 must use max(hac_lags, horizon - 1) and reject +/-inf ic_series."""
    from alpha_governor.governance.conditional_regime import (
        ConditionalRegimeConfig,
        evaluate_conditional_regime,
    )

    rng = np.random.default_rng(505)
    dates = pd.bdate_range("2019-01-02", periods=300)
    ic_20 = pd.Series(
        np.convolve(rng.normal(0.02, 0.05, 320), np.ones(20) / 20.0, mode="valid")[:300],
        index=dates,
    )
    reg = pd.Series(["RISK_OFF" if (i // 30) % 2 == 0 else "RISK_ON" for i in range(300)], index=dates)
    r_lag5 = evaluate_conditional_regime(
        "f_h20", ic_20, reg, ["RISK_OFF"], config=ConditionalRegimeConfig(horizon=20, hac_lags=5)
    )
    r_lag19 = evaluate_conditional_regime(
        "f_h20", ic_20, reg, ["RISK_OFF"], config=ConditionalRegimeConfig(horizon=20, hac_lags=19)
    )
    assert np.isclose(r_lag5.interaction_tstat, r_lag19.interaction_tstat)

    ic_inf = ic_20.copy()
    ic_inf.iloc[10] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        evaluate_conditional_regime("f_inf", ic_inf, reg, ["RISK_OFF"])


def test_r9_conditional_c2_c6_calendar_alignment_and_block_size_floor() -> None:
    """Ported from FE r9: C6 enforces block_size >= horizon and C2 stays calendar-aligned across NaN gaps."""
    rng = np.random.default_rng(905)
    n = 360
    dates = pd.bdate_range("2020-01-02", periods=n)
    reg = pd.Series(
        ["RISK_OFF" if (i // 30) % 2 == 0 else "RISK_ON" for i in range(n)],
        index=dates,
    )
    base_ic = pd.Series(
        np.where(reg == "RISK_OFF", 0.08, 0.01) + rng.normal(0.0, 0.03, n),
        index=dates,
    )

    # 1) C6 block_size < horizon must be floored to horizon
    r_small_blk = evaluate_conditional_regime(
        "f_blk",
        base_ic,
        reg,
        ["RISK_OFF"],
        config=ConditionalRegimeConfig(horizon=20, permutation_block_size=3, permutation_trials=100),
    )
    r_hor_blk = evaluate_conditional_regime(
        "f_blk",
        base_ic,
        reg,
        ["RISK_OFF"],
        config=ConditionalRegimeConfig(horizon=20, permutation_block_size=20, permutation_trials=100),
    )
    assert np.isclose(r_small_blk.permutation_pvalue, r_hor_blk.permutation_pvalue)
    c6_small = next(c for c in r_small_blk.gates if c.name == "C6_block_permutation_null")
    assert "block=20" in c6_small.detail

    # 2) C2 calendar-aligned HAC must NOT match NaN-compressed HAC when a 60-day gap separates blocks
    ic_gap = base_ic.copy()
    ic_gap.iloc[150:210] = np.nan
    ic_compressed = ic_gap.dropna()
    reg_compressed = reg.loc[ic_compressed.index]
    contig_dates = pd.bdate_range("2020-01-02", periods=len(ic_compressed))
    r_gap = evaluate_conditional_regime(
        "f_gap",
        ic_gap,
        reg,
        ["RISK_OFF"],
        config=ConditionalRegimeConfig(horizon=20, hac_lags=20, permutation_trials=50),
    )
    r_comp = evaluate_conditional_regime(
        "f_comp",
        pd.Series(ic_compressed.to_numpy(), index=contig_dates),
        pd.Series(reg_compressed.to_numpy(), index=contig_dates),
        ["RISK_OFF"],
        config=ConditionalRegimeConfig(horizon=20, hac_lags=20, permutation_trials=50),
    )
    assert np.isfinite(r_gap.interaction_tstat)
    assert np.isfinite(r_comp.interaction_tstat)
    assert not np.isclose(r_gap.interaction_tstat, r_comp.interaction_tstat, rtol=1e-6, atol=1e-6)
