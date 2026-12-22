"""Tests for Alpha-Governor v10.1 empirical upgrades (Fixes #17-#20)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.allocator.v10_governor import (
    POOL_SPECIALIST_ALLOWLIST,
    AlphaGovernorV10,
    V10GovernorConfig,
    compute_defensive_core_score,
)
from alpha_governor.reporting import audit_portfolio_beta_exposure
from alpha_governor.portfolio.v10_multi_horizon import build_static_hybrid_executor


def test_fix17_portfolio_beta_audit_flags_high_beta() -> None:
    rng = np.random.default_rng(7)
    br = 0.0008 + np.sin(np.linspace(0, 12 * np.pi, 252)) * 0.010
    # High-beta portfolio with zero Jensen's alpha
    pr_hi = 1.25 * br + rng.normal(0.0, 0.002, size=252)
    res_hi = audit_portfolio_beta_exposure(pr_hi, br, max_beta=1.05, max_down_beta=1.05, min_jensen_alpha=0.02)
    assert not res_hi.passed
    assert any("beta_exceeds" in w for w in res_hi.warnings)
    assert any("jensen_alpha_below" in w for w in res_hi.warnings)

    # Low-beta defensive hybrid with strong positive Jensen's alpha
    pr_def = 0.65 * br + 0.0006 + rng.normal(0.0, 0.0015, size=252)
    res_def = audit_portfolio_beta_exposure(pr_def, br, max_beta=1.05, max_down_beta=1.05, min_jensen_alpha=0.02, min_calmar=0.50)
    assert res_def.beta < 0.80
    assert res_def.jensen_alpha > 0.05
    assert res_def.passed


def test_fix17_defensive_core_score_bounded() -> None:
    idx = pd.Index([f"S{i:03d}" for i in range(40)])
    lv = pd.Series(np.linspace(-0.05, -0.01, 40), index=idx)
    dv = pd.Series(np.linspace(0.0, 0.06, 40), index=idx)
    ep = pd.Series(np.linspace(0.02, 0.15, 40), index=idx)
    score = compute_defensive_core_score(lv, dv, ep)
    assert float(score.min()) >= 0.0
    assert float(score.max()) <= 1.0
    assert score.iloc[-1] > score.iloc[0]


def test_fix19_pool_specialist_allowlist_blocks_broadcast() -> None:
    assert "ZZ800" not in POOL_SPECIALIST_ALLOWLIST["parkinson_to_cc_vol_ratio_20d"]
    assert "FullA_Liquid" in POOL_SPECIALIST_ALLOWLIST["parkinson_to_cc_vol_ratio_20d"]

    idx = pd.Index([f"S{i:03d}" for i in range(40)])
    alpha_in = {
        "cluster_neut_overnight_60d": pd.Series(np.arange(40, dtype=float), index=idx),
        "parkinson_to_cc_vol_ratio_20d": pd.Series(np.arange(40, dtype=float)[::-1], index=idx),
    }

    gov_zz800 = AlphaGovernorV10(
        V10GovernorConfig(pool_archetype="ZZ800", use_regime_tilt=False, enforce_pool_allowlist=True),
        custom_weights={"cluster_neut_overnight_60d": 0.6, "parkinson_to_cc_vol_ratio_20d": 0.4},
    )
    _, w_zz800, _ = gov_zz800.score_cross_section(alpha_in)
    assert "parkinson_to_cc_vol_ratio_20d" not in w_zz800
    assert w_zz800 == {"cluster_neut_overnight_60d": 1.0}

    gov_fulla = AlphaGovernorV10(
        V10GovernorConfig(pool_archetype="FullA_Liquid", use_regime_tilt=False, enforce_pool_allowlist=True),
        custom_weights={"cluster_neut_overnight_60d": 0.6, "parkinson_to_cc_vol_ratio_20d": 0.4},
    )
    _, w_fulla, _ = gov_fulla.score_cross_section(alpha_in)
    assert "parkinson_to_cc_vol_ratio_20d" in w_fulla
    assert abs(sum(w_fulla.values()) - 1.0) < 1e-9


def test_fix20_static_hybrid_executor_modes() -> None:
    ex_50 = build_static_hybrid_executor(30, mode="balanced_50_50")
    weights = {cfg.name: round(w, 4) for cfg, w in ex_50.sleeves}
    assert weights == {"med_20d": 0.28, "slow_40d": 0.22, "def_40d": 0.50}

    ex_70 = build_static_hybrid_executor(30, mode="enhanced_70_30")
    weights_70 = {cfg.name: round(w, 4) for cfg, w in ex_70.sleeves}
    assert weights_70 == {"med_20d": 0.40, "slow_40d": 0.30, "def_40d": 0.30}

    with pytest.raises(ValueError):
        build_static_hybrid_executor(30, mode="dynamic_vol_timing")
