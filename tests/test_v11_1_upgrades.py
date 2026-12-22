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
    RegimeState,
    SCHEMA_VERSION_MANIFEST_V1,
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
        "factor_compute_commit": "abc123",
        "factor_evaluation_commit": "def456",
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
