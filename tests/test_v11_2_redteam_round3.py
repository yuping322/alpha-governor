"""Round 3 full-codebase red-team audit regression tests (v11.2.0 bug-only freeze)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor._validation import sanitize_finite_weights
from alpha_governor.audit.portfolio_beta import audit_portfolio_beta_exposure
from alpha_governor.clustering.residualizer import (
    WardClusterResidualizer,
    WardResidualizerConfig,
)
from alpha_governor.clustering.stock_cluster import (
    DeterministicStockClusterer,
    StockClusterConfig,
)
from alpha_governor.execution.dual_cap_basket import (
    DualCapBasketConfig,
    _compute_raw_weights,
    _sanitize_holdings,
    build_dual_cap_buffered_basket,
)
from alpha_governor.execution.multi_horizon import compute_account_net_trades
from alpha_governor.execution.overlay import ExecutionOverlay1d
from alpha_governor.governance.crowding import (
    CrowdingConfig,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)
from alpha_governor.governance.lifecycle import FactorState, LifecycleManager
from alpha_governor.governance.regime_tilt import BoundedRegimeTilter
from alpha_governor.governance.weights import compute_endogenous_weights


def test_b3_01_overlay_nan_tradable_mask_and_np_bool_holdings() -> None:
    """NaN in tradable_mask must be treated as untradable (False), and np.bool_ weights rejected."""
    ov = ExecutionOverlay1d()
    reconciled = ov.reconcile_execution(
        target_weights={"A": 0.5, "B": 0.5, "C": np.bool_(True)},  # type: ignore[dict-item]
        current_weights={"B": 0.5, "D": np.bool_(True)},  # type: ignore[dict-item]
        tradable_mask=pd.Series({"A": float("nan"), "B": True, "C": True, "D": True}),
    )
    assert "A" not in reconciled
    assert "C" not in reconciled
    assert "D" not in reconciled
    assert reconciled["B"] == pytest.approx(0.5)

    ov2 = ExecutionOverlay1d()
    ov2.pending_exits.add("A")
    updated, executed = ov2.process_pending_exits(
        current_weights={"A": 0.5, "B": 0.5},
        tradable_mask=pd.Series({"A": float("nan"), "B": True}),
    )
    assert executed == []
    assert "A" in updated
    assert "A" in ov2.pending_exits

    held = ExecutionOverlay1d._extract_held_set({"A": np.bool_(True), "B": 0.25})  # type: ignore[dict-item]
    assert held == {"B"}


def test_b3_02_dual_cap_basket_waterfill_overflow_and_np_bool() -> None:
    """enforce_weight_caps=False must still honor max_single_weight; score_tilt must not overflow."""
    cfg = DualCapBasketConfig(
        top_k=5,
        max_single_weight=0.25,
        enforce_weight_caps=False,
        weighting_mode="score_tilt",
        score_tilt=3.0,
    )
    scores = pd.Series({f"S{i}": float(100 - i * 20) for i in range(5)})
    ind_map = {f"S{i}": f"I{i}" for i in range(5)}
    cls_map = {f"S{i}": f"C{i}" for i in range(5)}
    weights = build_dual_cap_buffered_basket(scores, None, ind_map, cluster_map=cls_map, cfg=cfg)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(weights.values()) <= cfg.max_single_weight + 1e-9

    raw_w = _compute_raw_weights(
        ["A", "B"], pd.Series({"A": 100.0, "B": 1.0}), "score_tilt", score_tilt=1500.0
    )
    assert np.all(np.isfinite(raw_w))
    assert float(raw_w[0]) == pytest.approx(1.0)

    clean_h = _sanitize_holdings({"A": np.bool_(True), "B": 0.4})  # type: ignore[dict-item]
    assert clean_h == {"B": pytest.approx(0.4)}


def test_b3_03_stock_cluster_all_nan_row_industry_nan_and_datetime_guards() -> None:
    """All-NaN rows must not raise RuntimeWarning; None/NaN industries & tz/NaT must be handled."""
    dates = pd.date_range("2025-01-01", periods=30, freq="B")
    rng = np.random.default_rng(42)
    rets = pd.DataFrame(rng.normal(0.0, 0.02, (30, 6)), index=dates, columns=[f"S{i}" for i in range(6)])
    rets.iloc[5, :] = np.nan

    eng = DeterministicStockClusterer(
        StockClusterConfig(
            lookback_days=30,
            min_coverage_ratio=0.5,
            n_clusters=2,
            min_cluster_size=2,
            max_cluster_size=4,
        )
    )
    snap = eng.fit_asof(
        rets,
        dates[-1],
        industry_map={"S0": None, "S1": float("nan"), "S2": "Tech", "S3": "Tech", "S4": "Fin", "S5": "Fin"},  # type: ignore[dict-item]
        log_circ_mv={"S0": np.bool_(True), "S1": 10.0, "S2": 11.0, "S3": 12.0, "S4": 13.0, "S5": 14.0},  # type: ignore[dict-item]
    )
    assert snap.n_clustered_stocks == 6

    snap_empty_ind = eng.fit_asof(
        rets,
        dates[-1],
        industry_map={"S0": "", "S1": "", "S2": "Tech", "S3": "Tech", "S4": "Fin", "S5": "Fin"},
        log_circ_mv={"S1": 10.0, "S2": 11.0, "S3": 12.0, "S4": 13.0, "S5": 14.0},
    )
    assert snap.cluster_map == snap_empty_ind.cluster_map

    with pytest.raises(ValueError, match="NaT"):
        eng.fit_asof(rets, pd.NaT)
    with pytest.raises(ValueError, match="timezone-naive"):
        eng.fit_asof(rets, pd.Timestamp("2025-02-11", tz="UTC"))

    rets_tz = rets.copy()
    rets_tz.index = rets_tz.index.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        eng.fit_asof(rets_tz, dates[-1])

    rets_nat = rets.copy()
    idx_list = list(rets_nat.index)
    idx_list[0] = pd.NaT
    rets_nat.index = pd.DatetimeIndex(idx_list)
    with pytest.raises(ValueError, match="NaT"):
        eng.fit_asof(rets_nat, dates[-1])


def test_b3_04_crowding_dirty_cluster_labels_and_datetime_guards() -> None:
    """None/NaN/blank cluster labels must map to C_UNCLUSTERED; NaT/tz must raise ValueError."""
    syms = [f"S{i:02d}" for i in range(20)]
    ff = pd.DataFrame({"f1": np.arange(20, 0, -1, dtype=float)}, index=syms)
    dirty_map = {
        s: (None if i % 4 == 0 else (float("nan") if i % 4 == 1 else ("  " if i % 4 == 2 else "C1")))
        for i, s in enumerate(syms)
    }
    clean_map = {s: ("C1" if i % 4 == 3 else "C_UNCLUSTERED") for i, s in enumerate(syms)}
    cfg = CrowdingConfig(top_pct=0.5, turnover_weight=0.0, valuation_weight=0.0, cluster_hhi_weight=1.0)

    r_dirty = compute_cross_sectional_crowding_raw(ff, cluster_map=dirty_map, cfg=cfg)  # type: ignore[arg-type]
    r_clean = compute_cross_sectional_crowding_raw(ff, cluster_map=clean_map, cfg=cfg)
    assert float(r_dirty["f1"]) == pytest.approx(float(r_clean["f1"]))

    df_tz = pd.DataFrame({"f1": [0.1, 0.2]}, index=pd.date_range("2025-01-01", periods=2, tz="UTC"))
    with pytest.raises(ValueError, match="timezone-naive"):
        compute_causal_crowding_percentile(df_tz, pd.Timestamp("2025-01-02"))

    df_ok = pd.DataFrame({"f1": [0.1, 0.2]}, index=pd.date_range("2025-01-01", periods=2))
    with pytest.raises(ValueError, match="NaT"):
        compute_causal_crowding_percentile(df_ok, pd.NaT)
    with pytest.raises(ValueError, match="timezone-naive"):
        compute_causal_crowding_percentile(df_ok, pd.Timestamp("2025-01-02", tz="UTC"))

    df_nat = pd.DataFrame({"f1": [0.1, 0.2]}, index=[pd.Timestamp("2025-01-01"), pd.NaT])
    with pytest.raises(ValueError, match="NaT"):
        compute_causal_crowding_percentile(df_nat, pd.Timestamp("2025-01-02"))


def test_b3_05_residualizer_nan_cluster_id_routes_to_fallback() -> None:
    """NaN cluster IDs must route to global fallback rather than forming singleton nan groups."""
    wcr = WardClusterResidualizer(WardResidualizerConfig(min_group_size=1))
    scores = pd.Series({"A": 1.0, "B": 2.0, "C": 10.0, "D": 20.0})
    out_nan = wcr.residualize_cross_section(
        scores, {"A": float("nan"), "B": float("nan"), "C": "C1", "D": "C1"}  # type: ignore[dict-item]
    )
    out_unc = wcr.residualize_cross_section(
        scores, {"A": "C_UNCLUSTERED", "B": "C_UNCLUSTERED", "C": "C1", "D": "C1"}
    )
    pd.testing.assert_series_equal(out_nan, out_unc)


def test_b3_06_portfolio_beta_ndim_and_overflow_safety() -> None:
    """Non-1D arrays must be rejected; extreme returns must not trigger RuntimeWarning or NaN."""
    with pytest.raises(ValueError, match="1D"):
        audit_portfolio_beta_exposure(np.zeros((30, 2)), np.zeros((30, 2)))

    res_high = audit_portfolio_beta_exposure(
        np.full(500, 5.0), np.linspace(-0.01, 0.01, 500)
    )
    assert np.isfinite(res_high.max_dd)
    assert np.isfinite(res_high.cagr)
    assert res_high.max_dd == pytest.approx(0.0)

    res_ext = audit_portfolio_beta_exposure(
        np.full(50, 1e200), np.linspace(1e200, 2e200, 50)
    )
    assert np.isfinite(res_ext.beta)
    assert np.isfinite(res_ext.sharpe)


def test_b3_07_lifecycle_accepts_np_bool_health() -> None:
    """LifecycleManager.update_states must accept numpy.bool_ identically to Python bool."""
    metrics = pd.DataFrame({"ewm_icir": [0.25]}, index=["f1"])
    lm_py = LifecycleManager(initial_states={"f1": FactorState.ACTIVE})
    lm_np = LifecycleManager(initial_states={"f1": FactorState.ACTIVE})
    s_py = lm_py.update_states("2025-01-10", metrics, data_health_ok=False)
    s_np = lm_np.update_states("2025-01-10", metrics, data_health_ok=np.bool_(False))  # type: ignore[arg-type]
    assert s_np == s_py == {"f1": FactorState.COOLDOWN}


def test_b3_08_none_and_np_bool_weight_sanitization_consistency() -> None:
    """None and np.bool_ must never crash or leak as 1.0 in weight helpers."""
    assert sanitize_finite_weights({"a": np.bool_(True), "b": 0.5}) == {"b": pytest.approx(0.5)}  # type: ignore[dict-item]

    tilted = BoundedRegimeTilter().compute_multipliers(
        {"f1": None, "f2": np.bool_(True), "f3": 0.5}  # type: ignore[dict-item]
    )
    assert tilted == {"f3": pytest.approx(1.0)}

    trades = compute_account_net_trades(
        {"A": None, "B": np.bool_(True), "C": 0.2},  # type: ignore[dict-item]
        {"A": 0.1, "B": 0.0, "C": 0.5},
    )
    assert trades == {"A": pytest.approx(0.1), "C": pytest.approx(0.3)}

    endog = compute_endogenous_weights(
        {"f1": None, "f2": np.bool_(True), "f3": 0.5},  # type: ignore[dict-item]
        prev_weights={"f3": None, "f1": np.bool_(True)},  # type: ignore[dict-item]
        val_mult={"f3": np.bool_(True)},  # type: ignore[dict-item]
    )
    assert endog == {"f3": pytest.approx(1.0)}
