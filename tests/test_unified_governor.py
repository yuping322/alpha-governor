"""Unified Governor v11.0 parity, manifest contract, strict PIT, and invariance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.clustering import META_HIGH_VOL, META_LOW_VOL
from alpha_governor.contracts import (
    SCHEMA_VERSION_MANIFEST_V1,
    BinaryGateRule,
    ContinuousAvoidGateRule,
    FactorMeta,
    RegimeState,
    load_factor_metas_from_manifest,
)
from alpha_governor.governance import (
    BoundedRegimeTilter,
    CrowdingConfig,
    FactorState,
    LifecycleConfig,
    LifecycleManager,
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
    apply_crowding_discount,
    bounded_rank_percentile,
    compute_causal_crowding_percentile,
    compute_shrunk_ir,
    project_capped_weights,
)
from tests.fixtures.synthetic import make_factor_excess_history


def _sample_manifest() -> dict:
    return {
        "schema_version": SCHEMA_VERSION_MANIFEST_V1,
        "factor_compute_commit": "5fb82c8",
        "factor_evaluation_commit": "e596e1a",
        "generated_at": "2026-12-22T00:00:00+00:00",
        "factors": {
            "f_defensive": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True},
            "f_risk_on": {"route": "MAIN_POOL", "direction": -1, "best_horizon": 10, "gate6_pass": True},
            "f_gate": {"route": "GATE_ONLY", "direction": -1, "best_horizon": 20, "gate6_pass": False},
        },
    }


def test_load_factor_metas_from_manifest_and_validation() -> None:
    metas = load_factor_metas_from_manifest(
        _sample_manifest(),
        pool_id="ZZ800",
        family_map={"f_defensive": "DEF", "f_risk_on": "FLOW", "f_gate": "RISK"},
        base_weight_map={"f_defensive": 0.60, "f_risk_on": 0.40},
        regime_affinity_map={"f_defensive": -1, "f_risk_on": 1},
        allowed_routes=("MAIN_POOL",),
        require_gate6_pass=True,
    )
    assert [m.factor_id for m in metas] == ["f_defensive", "f_risk_on"]
    assert metas[0].allowed_pools == frozenset({"ZZ800"})
    assert metas[0].regime_affinity == -1
    assert metas[1].regime_affinity == 1

    bad = _sample_manifest()
    bad["schema_version"] = "factor_manifest/0.9"
    with pytest.raises(ValueError, match="schema_version"):
        load_factor_metas_from_manifest(bad)

    bad_route = _sample_manifest()
    bad_route["factors"]["f_bad"] = {"route": "REJECT", "direction": 1, "best_horizon": 20, "gate6_pass": False}
    with pytest.raises(ValueError, match="invalid route"):
        load_factor_metas_from_manifest(bad_route)


def test_static_prior_stage1_binary_priority_safety_cap() -> None:
    """Binary hard gates must strictly take priority over continuous tail gates under safety cap."""
    idx = pd.Index([f"S{i:03d}" for i in range(40)])
    vals = np.linspace(0.0, 1.0, 40)
    alpha_in = {"f_a": pd.Series(vals, index=idx), "f_b": pd.Series(vals[::-1], index=idx)}

    # S038, S039 trigger binary gate; S000..S011 trigger continuous low-tail gate
    bin_s = pd.Series(0.0, index=idx)
    bin_s.loc["S038"] = 3.0
    bin_s.loc["S039"] = 4.0
    gate_in = {"g_bin": bin_s, "g_cont": pd.Series(vals, index=idx)}

    metas = [FactorMeta("f_a", "FAM1", base_weight=0.6), FactorMeta("f_b", "FAM2", base_weight=0.4)]
    cfg = UnifiedGovernorConfig(
        weight_mode="static_prior",
        max_total_exclusion_pct=0.05,  # floor(40 * 0.05) = 2
        binary_avoid_gates=(BinaryGateRule("g_bin", threshold=2.0, op=">="),),
        continuous_avoid_gates=(ContinuousAvoidGateRule("g_cont", drop_pct=0.30, drop_high_tail=False),),
    )
    gov = UnifiedAlphaGovernor(metas, cfg)
    scores, weights, excl = gov.score_cross_section(alpha_in, gate_inputs=gate_in)

    assert int(excl.sum()) == 2
    assert bool(excl.loc["S038"]) is True and bool(excl.loc["S039"]) is True
    assert np.isnan(scores.loc["S038"]) and np.isnan(scores.loc["S039"])
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)


def test_static_prior_explicit_regime_affinity_tilt_and_allowlist() -> None:
    """BoundedRegimeTilter relies strictly on FactorMeta.regime_affinity and respects pool allowlists."""
    metas = [
        FactorMeta("sig_x", "F1", base_weight=0.45, regime_affinity=-1),
        FactorMeta("sig_y", "F2", base_weight=0.35, regime_affinity=1),
        FactorMeta("sig_z", "F3", base_weight=0.20, regime_affinity=0, allowed_pools=frozenset({"FullA"})),
    ]
    tilter = BoundedRegimeTilter(0.70, 1.30)
    base = {"sig_x": 0.45, "sig_y": 0.35, "sig_z": 0.20}
    meta_map = {m.factor_id: m for m in metas}
    w_out = tilter.compute_multipliers(base, factor_meta=meta_map, mkt_vol_z=1.2, shibor_z=-0.6)

    risk_on = 0.5 * 1.2 - 0.5 * (-0.6)
    delta = float(np.tanh(0.5 * risk_on)) * 0.30
    exp_raw = {"sig_x": 0.45 * (1.0 - delta), "sig_y": 0.35 * (1.0 + delta), "sig_z": 0.20}
    tot = sum(exp_raw.values())
    for k, v in exp_raw.items():
        assert w_out[k] == pytest.approx(v / tot, abs=1e-12)

    # Pool allowlist blocks sig_z on ZZ800 but allows it on FullA
    idx = pd.Index([f"S{i:02d}" for i in range(20)])
    vals = np.linspace(0.0, 1.0, 20)
    alpha_in = {k: pd.Series(vals, index=idx) for k in ("sig_x", "sig_y", "sig_z")}

    _, w_zz, _ = UnifiedAlphaGovernor(
        metas, UnifiedGovernorConfig(pool_id="ZZ800", use_regime_tilt=False, enforce_pool_allowlist=True)
    ).score_cross_section(alpha_in)
    assert "sig_z" not in w_zz and sum(w_zz.values()) == pytest.approx(1.0, abs=1e-12)

    _, w_fa, _ = UnifiedAlphaGovernor(
        metas, UnifiedGovernorConfig(pool_id="FullA", use_regime_tilt=False, enforce_pool_allowlist=True)
    ).score_cross_section(alpha_in, regime=RegimeState(mkt_vol_z=0.0, shibor_z=0.0))
    assert "sig_z" in w_fa and sum(w_fa.values()) == pytest.approx(1.0, abs=1e-12)


def test_causal_shrunk_ir_parity_crowding_meta_clusters_and_lifecycle() -> None:
    factors = [f"F{i}" for i in range(6)]
    fams = {"F0": "VAL", "F1": "VAL", "F2": "QUAL", "F3": "QUAL", "F4": "PV", "F5": "PV"}
    metas = [FactorMeta(f, fams[f]) for f in factors]
    signal_days, long_ex, veto_ex, meta_long, meta_veto = make_factor_excess_history(factors, n_periods=30, step_days=20)

    cfg = UnifiedGovernorConfig(
        weight_mode="causal_shrunk_ir",
        horizon_days=20,
        rolling_window_days=252,
        expanding_blend=0.75,
        shrinkage_k=12.0,
        factor_cap=0.30,
        family_cap=0.45,
        long_ir_threshold=0.05,
        veto_ir_threshold=0.10,
        use_corr_penalty=False,
        use_crowding_discount=False,
        use_meta_cluster_weights=False,
    )
    gov = UnifiedAlphaGovernor(metas, cfg)
    t = 500
    wl, _wv, meta_w = gov.compute_causal_weights(t=t, signal_days=signal_days, long_ex_df=long_ex, veto_ex_df=veto_ex)
    assert meta_w == {}

    cutoff = t - (cfg.horizon_days + 1)
    g_exp = [gi for gi, s in enumerate(signal_days) if s <= cutoff]
    g_roll = [gi for gi, s in enumerate(signal_days) if (cutoff - cfg.rolling_window_days) <= s <= cutoff]
    ir_l = (
        cfg.expanding_blend * compute_shrunk_ir(long_ex.iloc[g_exp][factors].to_numpy().T, cfg.shrinkage_k)
        + (1.0 - cfg.expanding_blend) * compute_shrunk_ir(long_ex.iloc[g_roll][factors].to_numpy().T, cfg.shrinkage_k)
    )
    expected_wl = project_capped_weights(
        pd.Series(ir_l, index=factors),
        fams,
        factor_cap=cfg.factor_cap,
        family_cap=cfg.family_cap,
        threshold=cfg.long_ir_threshold,
    )
    pd.testing.assert_series_equal(wl, expected_wl, check_exact=True)
    assert float(wl.max()) <= cfg.factor_cap + 1e-12
    for fam in ("VAL", "QUAL", "PV"):
        assert sum(float(wl[f]) for f, fm in fams.items() if fm == fam) <= cfg.family_cap + 1e-12

    # Crowding + meta-clusters + lifecycle gate
    crowding = pd.Series({"F0": 0.98, "F1": 0.30, "F2": 0.50, "F3": 0.50, "F4": 0.90, "F5": 0.20})
    mgr = LifecycleManager(
        config=LifecycleConfig(min_active_periods=2, cooldown_periods=3, demote_icir_thresh=-0.05, icir_column="ewm_icir"),
        initial_states={f: FactorState.ACTIVE for f in factors},
    )
    bad_metrics = pd.DataFrame({"ewm_icir": [-0.30] + [0.20] * 5}, index=factors)
    mgr.update_states(asof_date="2025-01-01", metrics_df=bad_metrics)
    mgr.update_states(asof_date="2025-01-02", metrics_df=bad_metrics)
    assert mgr.get_state("F0") == FactorState.COOLDOWN

    cfg2 = UnifiedGovernorConfig(
        weight_mode="causal_shrunk_ir",
        factor_cap=0.30,
        family_cap=0.50,
        use_crowding_discount=True,
        use_meta_cluster_weights=True,
        use_lifecycle_gate=True,
    )
    wl2, wv2, meta_w2 = UnifiedAlphaGovernor(metas, cfg2, lifecycle_manager=mgr).compute_causal_weights(
        t=t,
        signal_days=signal_days,
        long_ex_df=long_ex,
        veto_ex_df=veto_ex,
        crowding_pct=crowding,
        meta_long_ex_dfs=meta_long,
        meta_veto_ex_dfs=meta_veto,
    )
    assert float(wl2["F0"]) == 0.0 and float(wv2["F0"]) == 0.0
    assert META_LOW_VOL in meta_w2 and META_HIGH_VOL in meta_w2
    assert apply_crowding_discount(wl, crowding, 0.80, 0.35)["F0"] < wl["F0"]


def test_strict_pit_causality_and_bounded_rank_outlier_safety() -> None:
    factors = [f"F{i}" for i in range(6)]
    metas = [FactorMeta(f, f"FAM_{i % 3}") for i, f in enumerate(factors)]
    signal_days, long_ex, veto_ex, _, _ = make_factor_excess_history(factors, n_periods=30, step_days=20)
    t = 400
    cfg = UnifiedGovernorConfig(weight_mode="causal_shrunk_ir", horizon_days=20, factor_cap=0.30, family_cap=0.50)
    cutoff = t - (cfg.horizon_days + 1)

    long_mut, veto_mut = long_ex.copy(), veto_ex.copy()
    for gi, sd in enumerate(signal_days):
        if sd > cutoff:
            long_mut.iloc[gi] = 999.0
            veto_mut.iloc[gi] = -999.0

    wl_a, wv_a, _ = UnifiedAlphaGovernor(metas, cfg).compute_causal_weights(
        t=t, signal_days=signal_days, long_ex_df=long_ex, veto_ex_df=veto_ex
    )
    wl_b, wv_b, _ = UnifiedAlphaGovernor(metas, cfg).compute_causal_weights(
        t=t, signal_days=signal_days, long_ex_df=long_mut, veto_ex_df=veto_mut
    )
    pd.testing.assert_series_equal(wl_a, wl_b, check_exact=True)
    pd.testing.assert_series_equal(wv_a, wv_b, check_exact=True)

    # Crowding causality
    dates = pd.bdate_range("2025-01-02", periods=40)
    raw_hist = pd.DataFrame({"F0": np.linspace(0.0, 1.0, 40), "F1": np.linspace(1.0, 0.0, 40)}, index=dates)
    c_cfg = CrowdingConfig(history_window=30, min_history=20)
    pct_a = compute_causal_crowding_percentile(raw_hist, asof_date=dates[29], cfg=c_cfg)
    raw_mut = raw_hist.copy()
    raw_mut.iloc[30:] = -999.0
    pct_b = compute_causal_crowding_percentile(raw_mut, asof_date=dates[29], cfg=c_cfg)
    pd.testing.assert_series_equal(pct_a, pct_b, check_exact=True)

    # Outlier hijack prevention
    r1 = bounded_rank_percentile(pd.Series({"A": 1e6, "B": 2.0, "C": 1.0, "D": 0.0}))
    r2 = bounded_rank_percentile(pd.Series({"A": -5.0, "B": 3.0, "C": 2.0, "D": 1.0}))
    assert (0.5 * r1 + 0.5 * r2)["B"] > (0.5 * r1 + 0.5 * r2)["A"]
