"""Unit tests for Alpha-Governor v11.1 algorithmic & execution upgrades."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.clustering import (
    DeterministicStockClusterer,
    StockClusterConfig,
    align_clusters_hungarian,
    compute_adjusted_rand_index,
    ledoit_wolf_shrinkage_dual,
)
from alpha_governor.contracts import (
    SCHEMA_VERSION_MANIFEST_V1,
    RegimeState,
    load_factor_metas_from_manifest,
)
from alpha_governor.execution.dual_cap_basket import (
    DualCapBasketConfig,
    build_dual_cap_buffered_basket,
)
from alpha_governor.execution.multi_horizon import (
    DualHorizonStaggeredExecutor,
    SleeveExecutionConfig,
    compute_account_net_trades,
)
from alpha_governor.governance import (
    CausalAShareRegimeClassifier,
    EndogenousWeightConfig,
    RegimeClassifierConfig,
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
    compute_endogenous_weights,
)


def _make_clustered_returns(n_days: int = 140, n_stocks: int = 24, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    syms = [f"S{i:03d}" for i in range(n_stocks)]
    mkt = rng.normal(0.0, 0.012, size=(n_days, 1))
    # 4 latent thematic clusters
    latents = [rng.normal(0.0, 0.015, size=(n_days, 1)) for _ in range(4)]
    cols = []
    for i in range(n_stocks):
        grp = i // (n_stocks // 4)
        noise = rng.normal(0.0, 0.008, size=(n_days, 1))
        cols.append(mkt + latents[grp] + noise)
    return pd.DataFrame(np.hstack(cols), index=dates, columns=syms)


def test_stock_cluster_v11_1_ols_lw_cardinality_and_hungarian() -> None:
    ret = _make_clustered_returns(140, 24, seed=7)
    ind_map = {s: f"SW{i % 3}" for i, s in enumerate(ret.columns)}
    mv_map = {s: 20.0 + 0.1 * i for i, s in enumerate(ret.columns)}

    cfg = StockClusterConfig(
        lookback_days=100,
        n_clusters=4,
        winsorize_mad=4.0,
        use_ledoit_wolf=True,
        min_cluster_size=3,
        max_cluster_size=10,
        min_jaccard_align=0.30,
        hysteresis_confirm_steps=2,
        ari_drift_threshold=0.35,
    )
    clu = DeterministicStockClusterer(cfg)
    snap1 = clu.fit_asof(
        ret,
        ret.index[115],
        industry_map=ind_map,
        log_circ_mv=mv_map,
    )
    assert snap1.n_clustered_stocks == 24
    assert snap1.ledoit_wolf_delta is not None
    assert 0.0 <= snap1.ledoit_wolf_delta <= 1.0
    counts = pd.Series(snap1.cluster_map).value_counts()
    assert int(counts.min()) >= 3
    assert int(counts.max()) <= 10

    # Next weekly step with Hungarian alignment + hysteresis
    snap2 = clu.fit_asof(
        ret,
        ret.index[120],
        industry_map=ind_map,
        log_circ_mv=mv_map,
        prev_cluster_map=snap1.cluster_map,
    )
    assert snap2.aligned_from_prev is True
    assert snap2.ari_vs_prev is not None
    assert snap2.ari_vs_prev > 0.50


def test_ledoit_wolf_dual_and_ari_and_hungarian_helpers() -> None:
    rng = np.random.default_rng(11)
    Z = rng.normal(0.0, 1.0, size=(60, 40))
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    corr_s, delta = ledoit_wolf_shrinkage_dual(Z)
    assert corr_s.shape == (40, 40)
    assert 0.0 <= delta <= 1.0
    np.testing.assert_allclose(np.diag(corr_s), 1.0, atol=1e-12)

    prev = {"A": "C00", "B": "C00", "C": "C01", "D": "C01"}
    swapped = {"A": "C01", "B": "C01", "C": "C00", "D": "C00"}
    aligned = align_clusters_hungarian(prev, swapped, min_jaccard=0.30)
    assert aligned == prev
    assert compute_adjusted_rand_index(prev, aligned) == pytest.approx(1.0)


def test_causal_four_axis_regime_classifier_hysteresis() -> None:
    clf = CausalAShareRegimeClassifier(
        RegimeClassifierConfig(enter_confirm_days=2, exit_confirm_days=3)
    )
    # 1 day of strong RISK_ON should NOT flip yet (confirm=2)
    s1 = clf.update(breadth_z=2.0, size_spread_z=1.5, concentration_z=0.0, vol_ts_z=-0.5)
    assert s1.label == "NEUTRAL"
    assert 0.70 <= s1.gross_tilt <= 1.30
    # 2nd consecutive day confirms RISK_ON
    s2 = clf.update(breadth_z=2.0, size_spread_z=1.5, concentration_z=0.0, vol_ts_z=-0.5)
    assert s2.label == "RISK_ON"
    assert s2.gross_tilt > 1.0

    # Sudden STRESS spike confirms in 2 days
    clf.update(breadth_z=-2.2, size_spread_z=-1.5, concentration_z=2.2, vol_ts_z=2.5)
    s_stress = clf.update(breadth_z=-2.2, size_spread_z=-1.5, concentration_z=2.2, vol_ts_z=2.5)
    assert s_stress.label == "STRESS"
    assert s_stress.gross_tilt < 0.90


def test_conditional_regime_manifest_and_tilter() -> None:
    manifest = {
        "schema_version": SCHEMA_VERSION_MANIFEST_V1,
        "factor_compute_commit": "abc1231",
        "factor_evaluation_commit": "def4561",
        "generated_at": "2026-12-21T00:00:00Z",
        "factors": {
            "f_main": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True},
            "f_ro": {
                "route": "CONDITIONAL_REGIME",
                "direction": 1,
                "best_horizon": 10,
                "gate6_pass": True,
                "target_regimes": ["RISK_ON"],
                "regime_affinity": 1,
                "conditional_icir_by_regime": {"RISK_ON": 0.95, "RISK_OFF": 0.05},
                "off_regime_floor_ic": -0.005,
            },
            "f_rf": {
                "route": "CONDITIONAL_REGIME",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
                "target_regimes": ["RISK_OFF", "STRESS"],
                "regime_affinity": -1,
                "conditional_icir_by_regime": {"RISK_OFF": 0.88, "STRESS": 1.10},
                "off_regime_floor_ic": -0.008,
            },
        },
    }
    metas = load_factor_metas_from_manifest(manifest)
    meta_map = {m.factor_id: m for m in metas}
    assert meta_map["f_ro"].route == "CONDITIONAL_REGIME"
    assert meta_map["f_ro"].regime_affinity == 1
    assert meta_map["f_ro"].target_regimes == frozenset({"RISK_ON"})

    gov = UnifiedAlphaGovernor(metas, UnifiedGovernorConfig(use_regime_tilt=True))
    reg_on = RegimeState(breadth_z=1.8, size_spread_z=1.2, concentration_z=-0.2, vol_ts_z=-0.5, label="RISK_ON")
    reg_off = RegimeState(breadth_z=-1.8, size_spread_z=-1.2, concentration_z=1.5, vol_ts_z=1.8, label="STRESS")
    w_on = gov.compute_static_prior_weights(["f_main", "f_ro", "f_rf"], regime=reg_on)
    w_off = gov.compute_static_prior_weights(["f_main", "f_ro", "f_rf"], regime=reg_off)
    # Without actual state, neither the static nor explicit-weight path
    # may silently treat a conditional factor like a main-pool signal.
    for missing in (None, RegimeState()):
        assert gov.compute_static_prior_weights(
            ["f_main", "f_ro", "f_rf"], regime=missing
        ).to_dict() == {"f_main": 1.0}
        panel = {"f_main": pd.Series({"a": 0.5, "b": 1.5}), "f_ro": pd.Series({"a": 1.0, "b": -1.0})}
        _, weights, _ = gov.score_cross_section(panel, weights={"f_main": 0.4, "f_ro": 0.6}, regime=missing)
        assert weights == {"f_main": 1.0}
    # Warm-up must apply the same evidence check before normalizing weights.
    empty = pd.DataFrame(columns=["f_main", "f_ro", "f_rf"], dtype=float)
    with pytest.warns(UserWarning, match="warmup"):
        without_state, _, _ = gov.compute_causal_weights(0, [], empty, empty)
    assert without_state["f_main"] == 1.0
    assert without_state["f_ro"] == without_state["f_rf"] == 0.0
    with pytest.warns(UserWarning, match="warmup"):
        with_state, _, _ = gov.compute_causal_weights(0, [], empty, empty, regime=reg_on)
    assert with_state["f_ro"] > 0.0
    assert w_on["f_ro"] > w_on["f_rf"]
    assert w_off["f_rf"] > w_off["f_ro"]


def test_endogenous_weights_asymmetric_ema_and_deadband() -> None:
    base = {"f1": 0.5, "f2": 0.5}
    # f1 suffers high downside vol, turnover surge, and persistent drawdown
    w1 = compute_endogenous_weights(
        base,
        downside_vol_ratio={"f1": 2.25, "f2": 0.9},
        turnover_surge_ratio={"f1": 2.5, "f2": 1.0},
        drawdown_z={"f1": 2.0, "f2": 0.0},
        lag1_autocorr={"f1": 0.6, "f2": 0.0},
    )
    assert w1["f1"] < w1["f2"]
    assert pytest.approx(sum(w1.values()), abs=1e-9) == 1.0

    # Deadband suppresses tiny change (< 0.01)
    prev = {"f1": 0.50, "f2": 0.50}
    w_dead = compute_endogenous_weights(
        {"f1": 0.504, "f2": 0.496},
        prev_weights=prev,
        config=EndogenousWeightConfig(deadband=0.01),
    )
    assert w_dead["f1"] == pytest.approx(0.50)

    # Asymmetric EMA: downward step uses eta_down=0.50 (faster than upward 0.20)
    w_cut = compute_endogenous_weights(
        {"f1": 0.10, "f2": 0.90},
        prev_weights={"f1": 0.50, "f2": 0.50},
        config=EndogenousWeightConfig(eta_down=0.50, eta_up=0.20, deadband=0.0),
    )
    # Raw smoothed: f1 = 0.50 + 0.50*(0.10-0.50) = 0.30, f2 = 0.50 + 0.20*(0.90-0.50) = 0.58 -> norm f1 = 0.30/0.88
    assert w_cut["f1"] == pytest.approx(0.30 / 0.88, abs=1e-6)


def test_upstream_veto_no_cash_drag_and_account_net_execution() -> None:
    scores = pd.Series({f"S{i:02d}": 10.0 - i for i in range(10)})
    ind_map = {f"S{i:02d}": f"IND{i % 5}" for i in range(10)}
    # Veto top-2 buys upstream -> basket must still fill full top_k=4 (sum=1.0, zero cash drag)
    basket = build_dual_cap_buffered_basket(
        scores=scores,
        prev_holdings={},
        industry_map=ind_map,
        cfg=DualCapBasketConfig(top_k=4, industry_cap=0.50, max_single_weight=0.50),
        upstream_veto_syms={"S00", "S01"},
    )
    assert len(basket) == 4
    assert "S00" not in basket and "S01" not in basket
    assert sum(basket.values()) == pytest.approx(1.0, abs=1e-9)

    # Account-level net target execution across staggered sleeves
    sleeves = [
        (SleeveExecutionConfig(name="s1", horizon_days=10, n_tranches=2, top_k=4, factor_half_life_days=10.0), 0.5),
        (SleeveExecutionConfig(name="s2", horizon_days=10, n_tranches=2, top_k=4, factor_half_life_days=10.0), 0.5),
    ]
    ex = DualHorizonStaggeredExecutor(sleeves)
    w0 = ex.step(0, {"s1": scores, "s2": scores}, ind_map, net_target_execution=True)
    # Day 5: identical scores -> net trades should be empty (zero wash/stamp duty)
    w5 = ex.step(5, {"s1": scores, "s2": scores}, ind_map, net_target_execution=True)
    assert ex.last_net_trades == {}
    assert compute_account_net_trades(w0, w5) == {}


def test_v11_1_systemic_config_and_nan_hardening() -> None:
    from alpha_governor.contracts import FactorMeta
    from alpha_governor.governance.regime_tilt import BoundedRegimeTilter

    # 1. Cross-repo REGIME_SCOPED route symmetry
    fm = FactorMeta(
        factor_id="f_scoped",
        family="momentum",
        direction=1,
        route="REGIME_SCOPED",
        gate6_pass=True,
        valid_regime="RISK_ON",
        eval_window_days=120,
    )
    assert fm.route == "REGIME_SCOPED"
    assert fm.valid_regime == "RISK_ON"
    assert fm.eval_window_days == 120

    # 2. RegimeClassifierConfig bounds match RegimeState [0.70, 1.30]
    with pytest.raises(ValueError):
        RegimeClassifierConfig(min_tilt=0.50, max_tilt=1.50)
    with pytest.raises(ValueError):
        RegimeClassifierConfig(enter_stress_z=0.5, exit_stress_z=1.5)
    with pytest.raises(ValueError):
        RegimeClassifierConfig(enter_confirm_days=True)  # type: ignore[arg-type]

    # 3. EndogenousWeightConfig validation & prev_weights NaN/Inf sanitization
    with pytest.raises(ValueError):
        EndogenousWeightConfig(alpha_min=1.5, alpha_max=1.0)
    with pytest.raises(ValueError):
        EndogenousWeightConfig(eta_down=1.5)
    w = compute_endogenous_weights(
        {"a": 0.5, "b": 0.5, "bad": float("nan")},
        prev_weights={"a": float("nan"), "b": float("inf")},
    )
    assert set(w.keys()) == {"a", "b"}
    assert all(np.isfinite(list(w.values())))
    assert sum(w.values()) == pytest.approx(1.0)

    # 4. BoundedRegimeTilter NaN/Inf sanitization
    tilter = BoundedRegimeTilter()
    tw = tilter.compute_multipliers({"a": 0.5, "b": float("nan"), "c": float("inf")})
    assert tw == {"a": pytest.approx(1.0)}

    # 5. StockClusterConfig cardinality & bounds
    with pytest.raises(ValueError):
        StockClusterConfig(min_cluster_size=10, max_cluster_size=5)
    with pytest.raises(ValueError):
        StockClusterConfig(winsorize_mad=-1.0)

    # 6. DualCapBasketConfig, SleeveExecutionConfig, UnifiedGovernorConfig, net trades
    with pytest.raises((TypeError, ValueError)):
        DualCapBasketConfig(top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SleeveExecutionConfig(name="s", horizon_days=20, n_tranches=2, top_k=0, factor_half_life_days=10.0)
    with pytest.raises(ValueError):
        SleeveExecutionConfig(name="s", horizon_days=20, n_tranches=2, top_k=10, factor_half_life_days=-5.0)
    with pytest.raises(ValueError):
        UnifiedGovernorConfig(weight_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        UnifiedGovernorConfig(neutralize_mode="invalid")  # type: ignore[arg-type]

    trades = compute_account_net_trades({"A": float("nan"), "B": 0.5}, {"A": 0.2, "B": float("inf")})
    assert all(np.isfinite(list(trades.values())))
    assert trades == {"A": pytest.approx(0.2), "B": pytest.approx(-0.5)}


def test_v11_1_round4_framework_ssot_and_causality_hardening() -> None:
    from alpha_governor.audit.portfolio_beta import audit_portfolio_beta_exposure
    from alpha_governor.clustering.residualizer import WardResidualizerConfig
    from alpha_governor.execution.overlay import ExecutionOverlay1d
    from alpha_governor.governance.crowding import (
        CrowdingConfig,
        compute_causal_crowding_percentile,
        compute_cross_sectional_crowding_raw,
    )
    from alpha_governor.governance.lifecycle import LifecycleConfig
    from alpha_governor.governance.weights import (
        apply_crowding_discount,
        build_static9_invvol_ir_weights,
        project_capped_weights,
    )

    # 1. All config dataclasses reject invalid / bool / NaN / Inf via _validation SSOT
    with pytest.raises(ValueError):
        CrowdingConfig(max_discount=-0.1)
    with pytest.raises(TypeError):
        CrowdingConfig(history_window=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WardResidualizerConfig(lookback_days=0)
    with pytest.raises(TypeError):
        WardResidualizerConfig(min_group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LifecycleConfig(min_active_periods=0)
    with pytest.raises(ValueError):
        LifecycleConfig(demote_icir_thresh=float("nan"))
    with pytest.raises(ValueError):
        UnifiedGovernorConfig(factor_cap=0.0)
    with pytest.raises(ValueError):
        UnifiedGovernorConfig(ema_alpha=2.0)
    with pytest.raises(TypeError):
        DualCapBasketConfig(industry_cap=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ExecutionOverlay1d(overlay_weight=True)  # type: ignore[arg-type]

    # 2. portfolio_beta chronological alignment & unsorted index invariance
    dates = pd.bdate_range("2023-01-01", periods=60)
    rng = np.random.default_rng(123)
    p_ret = pd.Series(rng.normal(0.001, 0.01, 60), index=dates)
    m_ret = pd.Series(rng.normal(0.0005, 0.01, 60), index=dates)
    a1 = audit_portfolio_beta_exposure(p_ret, m_ret)
    a2 = audit_portfolio_beta_exposure(p_ret.iloc[::-1], m_ret.iloc[::-1])
    assert a1.beta == pytest.approx(a2.beta, abs=1e-12)
    assert a1.max_dd == pytest.approx(a2.max_dd, abs=1e-12)
    assert a1.cagr == pytest.approx(a2.cagr, abs=1e-12)
    with pytest.raises(ValueError):
        audit_portfolio_beta_exposure(p_ret, m_ret, periods_per_year=0.0)

    # 3. Crowding unsorted index invariance & Inf filtering
    hist = pd.DataFrame(
        {"f1": [1.0, 2.0, np.inf, np.nan, 3.0, 4.0, 5.0, 6.0]},
        index=dates[:8],
    )
    cfg = CrowdingConfig(history_window=6, min_history=3)
    cp1 = compute_causal_crowding_percentile(hist, dates[7], cfg)
    cp2 = compute_causal_crowding_percentile(hist.iloc[::-1], dates[7], cfg)
    assert cp1["f1"] == pytest.approx(cp2["f1"], abs=1e-12)
    assert np.isfinite(cp1["f1"])

    raw_c = compute_cross_sectional_crowding_raw(
        pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0, np.inf]}, index=list("ABCDEF")),
        turnover_series=pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, np.inf], index=list("ABCDEF")),
    )
    assert np.isfinite(raw_c["f1"])

    # 4. Weights NaN/Inf sanitization across apply_crowding_discount, project_capped_weights, static9
    acd = apply_crowding_discount(
        pd.Series({"a": 0.5, "b": 0.5, "c": np.inf}),
        pd.Series({"a": np.nan, "b": np.inf, "c": 0.9}),
    )
    assert np.all(np.isfinite(acd.to_numpy(dtype=float)))
    pw = project_capped_weights(
        pd.Series({"a": np.nan, "b": np.inf, "c": 0.5}),
        {"a": "F1", "b": "F1", "c": "F2"},
    )
    assert np.all(np.isfinite(pw.to_numpy(dtype=float)))
    s9 = build_static9_invvol_ir_weights(
        {"a": float("nan"), "b": float("inf"), "c": 0.8},
        {"a": 0.1, "b": float("nan"), "c": 0.2},
    )
    assert all(np.isfinite(list(s9.values())))
    assert sum(s9.values()) == pytest.approx(1.0)

    # 5. ExecutionOverlay1d filters ±Inf cleanly
    ov = ExecutionOverlay1d(overlay_weight=0.15, veto_bottom_pct=0.20)
    adj, _vetoed = ov.adjust_buy_scores(
        pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0}),
        pd.Series({"A": -np.inf, "B": 1.0, "C": 2.0, "D": 3.0, "E": np.inf}),
    )
    assert np.all(np.isfinite(adj.dropna().to_numpy(dtype=float)))


def test_v11_1_round6_route_isolation_and_strict_boundaries() -> None:
    from alpha_governor.contracts import BinaryGateRule, FactorMeta
    from alpha_governor.execution.dual_cap_basket import build_dual_cap_buffered_basket
    from alpha_governor.execution.overlay import ExecutionOverlay1d
    from alpha_governor.governance.governor import UnifiedAlphaGovernor
    from alpha_governor.governance.lifecycle import LifecycleConfig
    from alpha_governor.governance.regime_tilt import BoundedRegimeTilter

    # 1. P0 route isolation: GATE_ONLY and ENTRY_OVERLAY must never leak into Stage-2 alpha weights
    metas = [
        FactorMeta("f_main", "fam1", route="MAIN_POOL", base_weight=1.0),
        FactorMeta("f_gate", "fam2", route="GATE_ONLY", base_weight=1.0),
        FactorMeta("f_ovl", "fam3", route="ENTRY_OVERLAY", base_weight=1.0),
    ]
    gov = UnifiedAlphaGovernor(metas)
    w_sp = gov.compute_static_prior_weights(["f_main", "f_gate", "f_ovl"])
    assert list(w_sp.index) == ["f_main"]
    assert w_sp["f_main"] == pytest.approx(1.0)

    df_ex = pd.DataFrame({"f_main": [0.02] * 20})
    wl, wv, _ = gov.compute_causal_weights(
        t=30, signal_days=list(range(20)), long_ex_df=df_ex, veto_ex_df=df_ex
    )
    assert wl["f_gate"] == 0.0
    assert wl["f_ovl"] == 0.0
    assert wl["f_main"] == pytest.approx(1.0)
    assert wv["f_gate"] == 0.0

    # Explicit weights in score_cross_section must also block GATE_ONLY / ENTRY_OVERLAY & Inf/bool
    _sc, used_w, _excl = gov.score_cross_section(
        {
            "f_main": pd.Series([1.0, 2.0], index=["A", "B"]),
            "f_gate": pd.Series([2.0, 1.0], index=["A", "B"]),
        },
        weights={"f_main": 0.5, "f_gate": 0.5},
    )
    assert set(used_w.keys()) == {"f_main"}

    # 2. Duplicate factor_id and invalid custom_weights rejected
    with pytest.raises(ValueError, match="Duplicate factor_id"):
        UnifiedAlphaGovernor([metas[0], metas[0]])
    with pytest.raises(TypeError):
        UnifiedAlphaGovernor([metas[0]], custom_weights={"f_main": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        UnifiedAlphaGovernor([metas[0]], custom_weights={"f_main": float("nan")})

    # 3. Non-str integer symbol indices align cleanly across alpha_inputs and gate_inputs
    gov_gate = UnifiedAlphaGovernor(
        [FactorMeta("f_main", "fam1", route="MAIN_POOL")],
        config=UnifiedGovernorConfig(binary_avoid_gates=(BinaryGateRule("f_gate", threshold=1.0, op=">="),)),
    )
    sc_int, _, excl_int = gov_gate.score_cross_section(
        {"f_main": pd.Series([1.0, 2.0, 3.0], index=[101, 102, 103])},
        gate_inputs={"f_gate": pd.Series([1.0, 0.0, 0.0], index=[101, 102, 103])},
    )
    assert bool(excl_int["101"]) is True
    assert np.isfinite(sc_int["102"]) and np.isfinite(sc_int["103"])

    # 4. BoundedRegimeTilter, DualHorizonStaggeredExecutor, LifecycleConfig, net trades strict guards
    with pytest.raises(ValueError):
        BoundedRegimeTilter(float("nan"), 1.3)
    with pytest.raises(TypeError):
        BoundedRegimeTilter(True, 1.3)  # type: ignore[arg-type]

    s_cfg = SleeveExecutionConfig(name="s1", horizon_days=10, n_tranches=2, top_k=5, factor_half_life_days=15.0)
    with pytest.raises(TypeError):
        DualHorizonStaggeredExecutor([(s_cfg, True)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        compute_account_net_trades({"A": 0.5}, {"A": 0.6}, min_trade_threshold=-0.1)
    with pytest.raises(TypeError):
        compute_account_net_trades({"A": 0.5}, {"A": 0.6}, min_trade_threshold=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        LifecycleConfig(demote_icir_thresh=0.5, recover_icir_thresh=0.1)
    with pytest.raises(ValueError):
        LifecycleConfig(retire_cooldown_limit=2, cooldown_periods=6)

    # 5. Duplicate symbol labels rejected consistently in dual_cap_basket and ExecutionOverlay1d
    with pytest.raises(ValueError, match="duplicate symbol"):
        build_dual_cap_buffered_basket(
            pd.Series([1.0, 2.0, 3.0], index=["A", "A", "B"]),
            None,
            {"A": "IND1", "B": "IND2"},
        )
    ov = ExecutionOverlay1d(overlay_weight=0.15, veto_bottom_pct=0.20)
    with pytest.raises(ValueError, match="duplicate symbol"):
        ov.get_vetoed_candidates(pd.Series([1.0, 2.0], index=["A", "A"]))
    # reconcile_execution filters ±Inf SF01 cleanly
    rec = ov.reconcile_execution(
        target_weights={"A": 0.5, "B": 0.5},
        current_weights={},
        tradable_mask=pd.Series({"A": True, "B": True}),
        sf01_scores=pd.Series({"A": np.inf, "B": 1.0}),
    )
    assert all(np.isfinite(list(rec.values())))


def test_v11_1_round7_duplicate_index_and_numeric_guards() -> None:
    from alpha_governor.governance.governor import bounded_rank_percentile
    from alpha_governor.governance.lifecycle import FactorState, LifecycleManager
    from alpha_governor.governance.weights import (
        compute_correlation_penalty,
        project_capped_weights,
    )

    # 1. CausalAShareRegimeClassifier.update rejects bool axes
    clf = CausalAShareRegimeClassifier()
    with pytest.raises(TypeError):
        clf.update(breadth_z=True, size_spread_z=0.0, concentration_z=0.0, vol_ts_z=0.0)  # type: ignore[arg-type]

    # 2. bounded_rank_percentile rejects invalid concave_power
    for bad_cp in (True, float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises((TypeError, ValueError)):
            bounded_rank_percentile(pd.Series([1.0, 2.0, 3.0]), concave_power=bad_cp)  # type: ignore[arg-type]

    # 3. project_capped_weights and compute_correlation_penalty reject duplicate labels & bool thresholds
    with pytest.raises(ValueError, match="duplicate"):
        project_capped_weights(pd.Series([0.5, 0.8], index=["f1", "f1"]), {"f1": "fam1"})
    with pytest.raises(ValueError, match="duplicate"):
        compute_correlation_penalty(
            pd.DataFrame([[1.0, 0.9], [0.9, 1.0]], index=["f1", "f1"], columns=["f1", "f1"])
        )
    with pytest.raises(TypeError):
        compute_correlation_penalty(pd.DataFrame(), threshold=False)  # type: ignore[arg-type]

    # 4. LifecycleManager.register_group rejects empty/blank group name
    lm = LifecycleManager()
    with pytest.raises(ValueError):
        lm.register_group("  ", FactorState.CANDIDATE)


def test_v11_1_round9_clustering_crowding_endogenous_hardening() -> None:
    from alpha_governor.clustering import (
        DeterministicStockClusterer,
        StockClusterConfig,
        WardClusterResidualizer,
        WardResidualizerConfig,
        apply_neutralization,
        blend_industry_and_cluster_neutralization,
        neutralize_by_group,
    )
    from alpha_governor.execution.dual_cap_basket import half_life_sell_buffer_pct
    from alpha_governor.governance.crowding import (
        CrowdingConfig,
        compute_causal_crowding_percentile,
        compute_cross_sectional_crowding_raw,
    )
    from alpha_governor.governance.weights import compute_endogenous_weights

    # 1. WardClusterResidualizer: integer index no KeyError, duplicate labels rejected,
    #    and fit_transform_panel aligns misordered eligible_mask columns
    res = WardClusterResidualizer(WardResidualizerConfig(min_group_size=2))
    out_int = res.residualize_cross_section(
        pd.Series([1.0, 2.0, 10.0, 12.0], index=[101, 102, 103, 104]),
        cluster_map={"101": "C00", "102": "C00", "103": "C01", "104": "C01"},
    )
    assert list(out_int.index) == [101, 102, 103, 104]
    assert out_int.loc[101] == pytest.approx(-0.5)
    assert out_int.loc[104] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="duplicate"):
        res.residualize_cross_section(pd.Series([1.0, 2.0], index=["A", "A"]), {})

    # 2. StockClusterConfig & DeterministicStockClusterer strict bounds & duplicate guards
    with pytest.raises(TypeError):
        StockClusterConfig(shrinkage_lambda=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StockClusterConfig(linkage_method="single")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StockClusterConfig(use_ledoit_wolf=1)  # type: ignore[arg-type]

    dates_dup = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    cl = DeterministicStockClusterer()
    with pytest.raises(ValueError, match="duplicate date"):
        cl.fit_asof(pd.DataFrame({"A": [0.01, 0.02, -0.01], "B": [0.0, 0.01, 0.02]}, index=dates_dup), "2024-01-02")

    # 3. apply_neutralization / neutralize_by_group / blend reject bool params & duplicate symbols
    df_ok = pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=["A", "B", "C"])
    with pytest.raises(TypeError):
        apply_neutralization(df_ok, "ward_cluster", min_group_size=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        blend_industry_and_cluster_neutralization(df_ok, {}, {}, cluster_blend=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate"):
        neutralize_by_group(pd.DataFrame({"f1": [1.0, 2.0]}, index=["A", "A"]), {"A": "G1"})

    # 4. CrowdingConfig min_history <= history_window, int-index alignment & duplicate date rejection
    with pytest.raises(ValueError):
        CrowdingConfig(history_window=10, min_history=20)
    raw_c = compute_cross_sectional_crowding_raw(
        pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=[1, 2, 3, 4, 5]),
        turnover_series=pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=[1, 2, 3, 4, 5]),
    )
    assert np.isfinite(raw_c["f1"])
    with pytest.raises(ValueError, match="duplicate"):
        compute_causal_crowding_percentile(pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=dates_dup), "2024-01-02")

    # 5. compute_endogenous_weights tolerates None/bool in optional multiplier maps & half_life rejects bool
    w_en = compute_endogenous_weights(
        {"f1": 0.5, "f2": 0.5},
        val_mult={"f1": None, "f2": True},  # type: ignore[dict-item]
        drawdown_z={"f1": None},  # type: ignore[dict-item]
    )
    assert w_en == {"f1": pytest.approx(0.5), "f2": pytest.approx(0.5)}
    with pytest.raises(TypeError):
        half_life_sell_buffer_pct(True)  # type: ignore[arg-type]


def test_v11_1_round11_manifest_regime_scoped_lifecycle_and_weights() -> None:
    from alpha_governor.contracts import (
        SCHEMA_VERSION_MANIFEST_V1,
        load_factor_metas_from_manifest,
    )
    from alpha_governor.governance.lifecycle import (
        FactorState,
        LifecycleConfig,
        LifecycleManager,
    )
    from alpha_governor.governance.weights import (
        cluster_capped_weights,
        shrunk_ir_weights,
    )

    # 1. REGIME_SCOPED route loaded from manifest receives base_weight=1.0 (not 0.0)
    payload = {
        "schema_version": SCHEMA_VERSION_MANIFEST_V1,
        "factor_compute_commit": "abc1231",
        "factor_evaluation_commit": "def4561",
        "generated_at": "2026-12-22T00:00:00Z",
        "factors": {
            "f_scoped": {
                "route": "REGIME_SCOPED",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
                "valid_regime": "RISK_ON",
                "eval_window_days": 120,
            },
            "f_gate": {
                "route": "GATE_ONLY",
                "direction": -1,
                "best_horizon": 5,
                "gate6_pass": False,
            },
        },
    }
    metas = load_factor_metas_from_manifest(payload)
    by_id = {m.factor_id: m for m in metas}
    assert by_id["f_scoped"].base_weight == pytest.approx(1.0)
    assert by_id["f_gate"].base_weight == pytest.approx(0.0)
    with pytest.raises(TypeError):
        load_factor_metas_from_manifest(payload, allowed_routes="MAIN_POOL")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        load_factor_metas_from_manifest(payload, require_gate6_pass=1)  # type: ignore[arg-type]

    # 2. LifecycleManager safely ignores bool / non-numeric ICIR and completes full state transitions
    lm = LifecycleManager(
        config=LifecycleConfig(
            min_active_periods=1,
            cooldown_periods=1,
            retire_cooldown_limit=2,
            shadow_periods=1,
            promote_icir_thresh=0.10,
            demote_icir_thresh=-0.05,
            recover_icir_thresh=0.10,
        ),
        initial_states={"g1": FactorState.CANDIDATE},
    )
    bad_df = pd.DataFrame({"ewm_icir": [True]}, index=["g1"])
    lm.update_states("2026-01-01", bad_df)
    assert lm.get_state("g1") == FactorState.CANDIDATE  # bool True must not falsely promote
    lm.update_states("2026-01-02", pd.DataFrame({"ewm_icir": [0.25]}, index=["g1"]))
    assert lm.get_state("g1") == FactorState.SHADOW
    lm.update_states("2026-01-03", pd.DataFrame({"ewm_icir": [0.25]}, index=["g1"]))
    assert lm.get_state("g1") == FactorState.ACTIVE
    lm.update_states("2026-01-04", pd.DataFrame({"ewm_icir": [0.25]}, index=["g1"]), data_health_ok={"g1": False})
    assert lm.get_state("g1") == FactorState.COOLDOWN

    # 3. shrunk_ir_weights & cluster_capped_weights smoke & invariants
    dates = pd.bdate_range("2024-01-01", periods=25)
    rng = np.random.default_rng(7)
    ic_df = pd.DataFrame(rng.normal(0.03, 0.05, size=(25, 4)), index=dates, columns=["f1", "f2", "f3", "f4"])
    w_df = shrunk_ir_weights(ic_df, max_weight=0.40, min_weight=0.10)
    assert w_df.shape == ic_df.shape
    assert np.allclose(w_df.sum(axis=1).to_numpy(), 1.0, atol=1e-9)

    cw = cluster_capped_weights(
        {"f1": 0.6, "f2": 0.2, "f3": 0.1, "f4": 0.1},
        {"f1": "C1", "f2": "C1", "f3": "C2", "f4": "C3"},
        max_cluster_weight=0.40,
    )
    assert cw.cluster_weights["C1"] <= 0.40 + 1e-9
    assert sum(cw.factor_weights.values()) == pytest.approx(1.0)


def test_v11_1_round12_standalone_public_function_hardening() -> None:
    from alpha_governor.clustering.stock_cluster import (
        align_clusters_hungarian,
        residualize_returns_ols,
    )
    from alpha_governor.contracts import FactorMeta
    from alpha_governor.execution.dual_cap_basket import project_dual_group_weight_caps
    from alpha_governor.governance.governor import UnifiedAlphaGovernor
    from alpha_governor.governance.weights import (
        apply_crowding_discount,
        build_static9_invvol_ir_weights,
        compute_shrunk_ir,
        project_capped_weights,
    )

    # 1. compute_causal_weights rejects bool t
    gov = UnifiedAlphaGovernor([FactorMeta("f1", "fam1")], config=UnifiedGovernorConfig(weight_mode="causal_shrunk_ir"))
    df_ex = pd.DataFrame({"f1": [0.02] * 20})
    with pytest.raises(TypeError):
        gov.compute_causal_weights(t=True, signal_days=list(range(20)), long_ex_df=df_ex, veto_ex_df=df_ex)  # type: ignore[arg-type]

    # 2. build_static9_invvol_ir_weights rejects invalid bounds & ignores bool dict values
    with pytest.raises(ValueError):
        build_static9_invvol_ir_weights({"a": 0.5}, {"a": 0.1}, min_ir_floor=float("nan"))
    with pytest.raises(ValueError):
        build_static9_invvol_ir_weights({"a": 0.5}, {"a": 0.1}, max_single_weight=0.0)
    with pytest.raises(TypeError):
        build_static9_invvol_ir_weights({"a": 0.5}, {"a": 0.1}, max_single_weight=True)  # type: ignore[arg-type]
    s9 = build_static9_invvol_ir_weights({"a": True, "b": 0.5}, {"a": 0.1, "b": 0.1}, max_single_weight=1.0)  # type: ignore[dict-item]
    assert s9["a"] == pytest.approx(0.0) and s9["b"] == pytest.approx(1.0)

    # 3. apply_crowding_discount, compute_shrunk_ir, project_capped_weights strict parameter guards
    with pytest.raises(TypeError):
        apply_crowding_discount(pd.Series({"a": 1.0}), pd.Series({"a": 0.9}), discount_start_pct=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        apply_crowding_discount(pd.Series({"a": True, "b": False}), pd.Series({"a": 0.9, "b": 0.1}))
    with pytest.raises(TypeError, match="bool"):
        apply_crowding_discount(pd.Series({"a": 0.5, "b": 0.5}), pd.Series({"a": True, "b": False}))
    with pytest.raises(ValueError, match="duplicate"):
        apply_crowding_discount(pd.Series([0.5, 0.5], index=["a", "a"]), pd.Series({"a": 0.9}))
    for bad_k in (True, -1.0, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            compute_shrunk_ir(np.ones((2, 10)), shrinkage_k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        project_capped_weights(pd.Series({"a": 1.0}), {"a": "f"}, factor_cap=0.0)
    with pytest.raises(TypeError):
        project_capped_weights(pd.Series({"a": 1.0}), {"a": "f"}, family_cap=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        project_capped_weights(pd.Series({"a": 1.0}), {"a": "f"}, threshold=float("nan"))

    # 4. project_dual_group_weight_caps, align_clusters_hungarian, residualize_returns_ols strict guards
    with pytest.raises(ValueError, match="duplicate"):
        project_dual_group_weight_caps(np.array([0.5, 0.5]), ["A", "A"], {"A": "I1"}, None, 0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError):
        project_dual_group_weight_caps(np.array([0.5, 0.5]), ["A", "B"], {"A": "I1", "B": "I2"}, None, 0.0, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError):
        project_dual_group_weight_caps(np.array([0.5, 0.5]), ["A", "B"], {"A": "I1", "B": "I2"}, None, 0.5, 0.5, 0.5, 0.5, n_iters=0)
    for bad_j in (True, -0.1, 1.5, float("nan")):
        with pytest.raises((TypeError, ValueError)):
            align_clusters_hungarian({"A": "C00"}, {"A": "C01"}, min_jaccard=bad_j)  # type: ignore[arg-type]
    for bad_w in (True, -1.0, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            residualize_returns_ols(np.ones((5, 5)), winsorize_mad=bad_w)  # type: ignore[arg-type]


def test_v11_1_round14_numeric_container_bool_hardening() -> None:
    """Round 14: SSOT reject_bool_numeric blocks bool Series/DataFrame/ndarray across all modules."""
    from alpha_governor.audit.portfolio_beta import audit_portfolio_beta_exposure
    from alpha_governor.clustering import (
        DeterministicStockClusterer,
        StockClusterConfig,
        WardClusterResidualizer,
        WardResidualizerConfig,
        ledoit_wolf_shrinkage_dual,
    )
    from alpha_governor.contracts import FactorMeta
    from alpha_governor.execution import (
        DualCapBasketConfig,
        build_dual_cap_buffered_basket,
    )
    from alpha_governor.governance.crowding import (
        CrowdingConfig,
        compute_causal_crowding_percentile,
        compute_cross_sectional_crowding_raw,
    )
    from alpha_governor.governance.governor import (
        UnifiedAlphaGovernor,
        UnifiedGovernorConfig,
        bounded_rank_percentile,
    )

    dates = pd.date_range("2025-01-01", periods=25, freq="B")
    bool_s = pd.Series([True, False] * 12 + [True], index=dates)
    num_s = pd.Series(np.linspace(-0.01, 0.02, 25), index=dates)

    # 1. portfolio_beta
    with pytest.raises(TypeError, match="bool"):
        audit_portfolio_beta_exposure(bool_s, num_s)
    with pytest.raises(TypeError, match="bool"):
        audit_portfolio_beta_exposure(np.array([True, False, True]), np.array([0.01, 0.02, -0.01]))

    # 2. stock_cluster & residualizer
    with pytest.raises(TypeError, match="bool"):
        ledoit_wolf_shrinkage_dual(np.array([[True, False], [False, True]]))
    bool_df = pd.DataFrame({"A": [True, False] * 12 + [True], "B": [False, True] * 12 + [False]}, index=dates)
    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=20, min_coverage_ratio=0.5, n_clusters=2))
    with pytest.raises(TypeError, match="bool"):
        clusterer.fit_asof(bool_df, asof_date=dates[-1])
    res = WardClusterResidualizer(WardResidualizerConfig(min_group_size=2))
    with pytest.raises(TypeError, match="bool"):
        res.residualize_cross_section(pd.Series({"A": True, "B": False}), {"A": "C0", "B": "C0"})
    with pytest.raises(TypeError, match="bool"):
        res.fit_transform_panel(bool_df, pd.DataFrame({"A": num_s, "B": num_s}, index=dates))

    # 3. dual_cap_basket
    cfg = DualCapBasketConfig(top_k=2, weighting_mode="sqrt_cap")
    with pytest.raises(TypeError, match="bool"):
        build_dual_cap_buffered_basket(pd.Series({"A": True, "B": False}), {}, {"A": "I1", "B": "I2"}, cfg=cfg)
    with pytest.raises(TypeError, match="bool"):
        build_dual_cap_buffered_basket(
            pd.Series({"A": 1.0, "B": 0.5}),
            {},
            {"A": "I1", "B": "I2"},
            cfg=cfg,
            total_mv_rmb=pd.Series({"A": True, "B": False}),
        )

    # 4. crowding (bool DataFrame & duplicate factor columns)
    with pytest.raises(TypeError, match="bool"):
        compute_causal_crowding_percentile(bool_df, dates[-1], CrowdingConfig(history_window=20, min_history=5))
    with pytest.raises(TypeError, match="bool"):
        compute_cross_sectional_crowding_raw(bool_df)
    dup_col_df = pd.DataFrame([[0.1, 0.2]] * 5, index=dates[:5], columns=["f1", "f1"])
    with pytest.raises(ValueError, match="duplicate"):
        compute_causal_crowding_percentile(dup_col_df, dates[4], CrowdingConfig(history_window=20, min_history=2))

    # 5. governor (bounded_rank_percentile + compute_causal_weights)
    with pytest.raises(TypeError, match="bool"):
        bounded_rank_percentile(pd.Series({"A": True, "B": False}))
    metas = [
        FactorMeta(factor_id="f1", family="MOM", route="MAIN_POOL", base_weight=0.5),
        FactorMeta(factor_id="f2", family="VAL", route="MAIN_POOL", base_weight=0.5),
    ]
    gov = UnifiedAlphaGovernor(metas, UnifiedGovernorConfig(weight_mode="causal_shrunk_ir"))
    bool_ex = pd.DataFrame({"f1": [True] * 25, "f2": [False] * 25}, index=range(25))
    num_ex = pd.DataFrame({"f1": np.linspace(0.0, 0.01, 25), "f2": np.linspace(0.01, 0.0, 25)}, index=range(25))
    with pytest.raises(TypeError, match="bool"):
        gov.compute_causal_weights(20, list(range(25)), bool_ex, num_ex)
