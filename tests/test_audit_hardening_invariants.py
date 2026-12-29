"""Comprehensive quantitative audit invariants, causality, idempotency, and AST guards."""

from __future__ import annotations

import ast
import datetime as dt
import json
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from alpha_governor.audit import audit_portfolio_beta_exposure
from alpha_governor.clustering import (
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
    WardClusterResidualizer,
    WardResidualizerConfig,
)
from alpha_governor.contracts import (
    SCHEMA_VERSION_MANIFEST_V1,
    FactorMeta,
    compute_manifest_sha256,
    load_factor_metas_from_manifest,
)
from alpha_governor.execution import (
    DualCapBasketConfig,
    DualHorizonStaggeredExecutor,
    ExecutionOverlay1d,
    SleeveExecutionConfig,
    build_dual_cap_buffered_basket,
    project_dual_group_weight_caps,
)
from alpha_governor.governance import (
    BoundedRegimeTilter,
    CrowdingConfig,
    EndogenousWeightConfig,
    FactorState,
    LifecycleConfig,
    LifecycleManager,
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
    apply_crowding_discount,
    build_static9_invvol_ir_weights,
    cluster_capped_weights,
    compute_causal_crowding_percentile,
    compute_correlation_penalty,
    compute_cross_sectional_crowding_raw,
    compute_endogenous_weights,
    compute_shrunk_ir,
    evaluate_conditional_regime,
    project_capped_weights,
    shrunk_ir_weights,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "alpha_governor"


# ---------------------------------------------------------------------------
# 1. Allocation & Constraint-Solver Numerical Robustness & Hard Invariants
# ---------------------------------------------------------------------------


def test_shrunk_ir_weights_extreme_degeneracies_and_hard_bounds() -> None:
    dates = pd.bdate_range("2022-01-03", periods=35)
    cols = ["f0", "f1", "f2", "f3"]

    for name, df in (
        ("all_negative", pd.DataFrame(-0.5, index=dates, columns=cols)),
        ("all_zero", pd.DataFrame(0.0, index=dates, columns=cols)),
        ("all_nan", pd.DataFrame(np.nan, index=dates, columns=cols)),
        (
            "huge_1e200",
            pd.DataFrame(
                {
                    "f0": [1e200] * 35,
                    "f1": [-1e200] * 35,
                    "f2": np.linspace(0.0, 1e200, 35),
                    "f3": np.linspace(1e200, 0.0, 35),
                },
                index=dates,
            ),
        ),
    ):
        w = shrunk_ir_weights(df, min_weight=0.05, max_weight=0.35, ema_alpha=0.25, lag=1)
        arr = w.to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(arr)), f"{name}: non-finite weights"
        np.testing.assert_allclose(arr.sum(axis=1), 1.0, atol=1e-12)
        assert (arr >= 0.05 - 1e-12).all(), f"{name}: min_weight breached"
        assert (arr <= 0.35 + 1e-12).all(), f"{name}: max_weight breached"

    # Single-strategy edge case
    w1 = shrunk_ir_weights(
        pd.DataFrame({"only": np.linspace(-0.1, 0.2, 30)}, index=dates[:30]),
        min_weight=0.0,
        max_weight=1.0,
        lag=1,
    )
    np.testing.assert_allclose(w1["only"].to_numpy(), 1.0, atol=1e-12)

    # Exact tight box (min_weight == max_weight == 1/N)
    w_tight = shrunk_ir_weights(
        pd.DataFrame(np.arange(140, dtype=float).reshape(35, 4), index=dates, columns=cols),
        min_weight=0.25,
        max_weight=0.25,
        lag=1,
    )
    np.testing.assert_allclose(w_tight.to_numpy(), 0.25, atol=1e-12)

    # Near-infeasible bounds fail closed
    with pytest.raises(ValueError, match="max_weight"):
        shrunk_ir_weights(
            pd.DataFrame(0.1, index=dates, columns=["a", "b", "c"]),
            min_weight=0.0,
            max_weight=0.333333333,
        )


def test_cluster_capped_weights_hard_invariants_and_fail_closed() -> None:
    # All-zero weights fallback preserves cluster caps
    res_zero = cluster_capped_weights(
        {"a1": 0.0, "a2": 0.0, "a3": 0.0, "b1": 0.0, "c1": 0.0},
        {"a1": "C1", "a2": "C1", "a3": "C1", "b1": "C2", "c1": "C3"},
        max_cluster_weight=0.40,
    )
    assert sum(res_zero.factor_weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(v <= 0.40 + 1e-12 for v in res_zero.cluster_weights.values())

    # Tight 1/3 cap over 3 clusters succeeds without breaching cap
    res_third = cluster_capped_weights(
        {"a": 0.9, "b": 0.1, "c": 0.0},
        {"a": "C1", "b": "C2", "c": "C3"},
        max_cluster_weight=1.0 / 3.0,
    )
    assert sum(res_third.factor_weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(res_third.cluster_weights.values()) <= 1.0 / 3.0 + 1e-12

    # Near-infeasible sum < 1.0 - 1e-12 fails closed
    with pytest.raises(ValueError, match="Infeasible"):
        cluster_capped_weights(
            {"a": 0.5, "b": 0.3, "c": 0.2},
            {"a": "C1", "b": "C2", "c": "C3"},
            max_cluster_weight=0.333333333,
        )

    # Missing or empty cluster mapping fails closed
    with pytest.raises(ValueError, match="missing"):
        cluster_capped_weights({"a": 0.5, "b": 0.5}, {"a": "C1"}, max_cluster_weight=0.6)
    # Empty cluster label maps deterministically to C_UNCLUSTERED and obeys cap (origin/main contract)
    res_blank = cluster_capped_weights(
        {"a": 0.8, "b": 0.2}, {"a": "C1", "b": ""}, max_cluster_weight=0.6
    )
    assert res_blank.cluster_weights["C1"] <= 0.6 + 1e-12
    assert res_blank.cluster_weights["C_UNCLUSTERED"] <= 0.6 + 1e-12
    assert sum(res_blank.factor_weights.values()) == pytest.approx(1.0, abs=1e-12)

    # Huge 1e308 weights do not overflow to 0/NaN
    res_huge = cluster_capped_weights(
        {"a": 1e308, "b": 1e308, "c": 1e308},
        {"a": "C1", "b": "C2", "c": "C3"},
        max_cluster_weight=0.40,
    )
    assert sum(res_huge.factor_weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(res_huge.cluster_weights.values()) <= 0.40 + 1e-12


def test_project_capped_weights_all_negative_zero_nan_respects_hard_caps() -> None:
    # 8 factors in FAM_A, 2 factors in FAM_B -> feasible with factor_cap=0.25, family_cap=0.50
    fids = [f"A{i}" for i in range(8)] + ["B0", "B1"]
    fam_map = {f: ("FAM_A" if f.startswith("A") else "FAM_B") for f in fids}

    for raw in (
        pd.Series(-0.5, index=fids),
        pd.Series(0.0, index=fids),
        pd.Series(np.nan, index=fids),
        pd.Series(1e308, index=fids),
    ):
        w = project_capped_weights(raw, fam_map, factor_cap=0.25, family_cap=0.50)
        assert np.all(np.isfinite(w.to_numpy()))
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-12)
        assert float(w.min()) >= -1e-12
        assert float(w.max()) <= 0.25 + 1e-12
        fam_a_sum = float(w[[f for f in fids if f.startswith("A")]].sum())
        fam_b_sum = float(w[["B0", "B1"]].sum())
        assert fam_a_sum <= 0.50 + 1e-12
        assert fam_b_sum <= 0.50 + 1e-12

    # 0 active factors -> all zeros
    w_zero = project_capped_weights(pd.Series(0.5, index=fids), fam_map, active_ids=[])
    assert float(w_zero.sum()) == 0.0

    # Bool Series rejected
    with pytest.raises(TypeError, match="bool"):
        project_capped_weights(pd.Series([True, False], index=["a", "b"]), {"a": "F1", "b": "F2"})


def test_static9_endogenous_corr_penalty_and_tilter_extremes() -> None:
    # Static-9 with 30 factors (>15) converges strictly within cap
    ir_vals = {f"f{i:02d}": (10.0 if i < 20 else 0.01) for i in range(30)}
    vol_vals = dict.fromkeys(ir_vals, 0.1)
    w_s9 = build_static9_invvol_ir_weights(ir_vals, vol_vals, max_single_weight=0.04)
    assert sum(w_s9.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(w_s9.values()) <= 0.04 + 1e-12

    # Endogenous weights: tiny downside_vol_ratio & huge base/prev weights
    w_en1 = compute_endogenous_weights(
        {"a": 0.5, "b": 0.5},
        downside_vol_ratio={"a": 1e-300, "b": 1.0},
        config=EndogenousWeightConfig(downside_vol_gamma=10.0),
    )
    assert sum(w_en1.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(np.isfinite(list(w_en1.values())))

    w_en2 = compute_endogenous_weights(
        {"a": 1e308, "b": 1e308},
        prev_weights={"a": 1e308, "b": 1e308},
    )
    assert sum(w_en2.values()) == pytest.approx(1.0, abs=1e-12)

    # Correlation penalty: singular, non-PSD, all-NaN, 1x1, non-square fail-closed
    c_sing = pd.DataFrame(np.ones((4, 4)), index=list("ABCD"), columns=list("ABCD"))
    assert np.all(np.isfinite(compute_correlation_penalty(c_sing).to_numpy()))
    matrix = np.full((4, 4), -0.9)
    np.fill_diagonal(matrix, 1.0)
    c_nonpsd = pd.DataFrame(matrix, index=list("ABCD"), columns=list("ABCD"))
    assert np.all(np.isfinite(compute_correlation_penalty(c_nonpsd).to_numpy()))
    c_nan = pd.DataFrame(np.nan, index=list("AB"), columns=list("AB"))
    np.testing.assert_allclose(compute_correlation_penalty(c_nan).to_numpy(), 1.0)
    with pytest.raises(ValueError, match="square"):
        compute_correlation_penalty(pd.DataFrame([[1.0, 0.2]], index=["A"], columns=["A", "B"]))
    with pytest.raises(TypeError, match="bool"):
        compute_correlation_penalty(pd.DataFrame([[True, False], [False, True]], index=["A", "B"], columns=["A", "B"]))

    # compute_shrunk_ir extreme 1e200 without overflow RuntimeWarning
    ir_big = compute_shrunk_ir(np.array([[1e200] * 10, np.linspace(0.0, 1e200, 10)]))
    assert np.all(np.isfinite(ir_big))

    # BoundedRegimeTilter and apply_crowding_discount with 1e308
    tw = BoundedRegimeTilter().compute_multipliers({"a": 1e308, "b": 1e308}, mkt_vol_z=1.0, shibor_z=0.0)
    assert sum(tw.values()) == pytest.approx(1.0, abs=1e-12)
    cd = apply_crowding_discount(pd.Series({"a": 1e308, "b": 1e308}), pd.Series({"a": 0.95, "b": 0.10}))
    assert np.all(np.isfinite(cd.to_numpy()))


def test_dual_cap_projection_hard_caps_and_score_tilt_overflow() -> None:
    syms = [f"S{i:03d}" for i in range(50)]
    scores = pd.Series([1e10] + [0.0] * 49, index=syms)
    ind_map = {s: f"I{i % 5}" for i, s in enumerate(syms)}
    clu_map = {s: f"C{i % 4:02d}" for i, s in enumerate(syms)}

    w = build_dual_cap_buffered_basket(
        scores,
        None,
        ind_map,
        cluster_map=clu_map,
        cfg=DualCapBasketConfig(
            top_k=20,
            weighting_mode="score_tilt",
            score_tilt=300.0,
            max_single_weight=0.08,
            industry_cap=0.25,
            cluster_cap=0.35,
        ),
    )
    assert all(np.isfinite(list(w.values())))
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(w.values()) <= 0.08 + 1e-9

    # enforce_weight_caps=False still strictly respects max_single_weight
    w_nc = build_dual_cap_buffered_basket(
        scores,
        None,
        ind_map,
        cfg=DualCapBasketConfig(
            top_k=20,
            weighting_mode="score_tilt",
            score_tilt=300.0,
            max_single_weight=0.08,
            enforce_weight_caps=False,
        ),
    )
    assert max(w_nc.values()) <= 0.08 + 1e-9

    # Jointly saturated industry x cluster caps never blow past caps via w /= total
    # IND_0 has A, B (cap 0.5); IND_1 has C, D (cap 0.5) -> ind_feasible=True
    # C00 has A, C (cap 0.5); C_UNCLUSTERED has B, D (cap 0.1) -> clu_feasible=False unless 3 clusters
    # Create a jointly infeasible 3-industry x 3-cluster matrix where caps alone look feasible:
    sel6 = ["S0", "S1", "S2", "S3", "S4", "S5"]
    ind6 = {"S0": "I0", "S1": "I0", "S2": "I1", "S3": "I1", "S4": "I2", "S5": "I2"}
    clu6 = {"S0": "C0", "S1": "C0", "S2": "C0", "S3": "C0", "S4": "C1", "S5": "C2"}
    w_j = project_dual_group_weight_caps(
        np.ones(6),
        sel6,
        ind6,
        clu6,
        max_single_weight=0.40,
        industry_cap=0.40,
        cluster_cap=0.40,
        unclustered_cap=0.10,
    )
    assert np.all(np.isfinite(w_j))
    assert float(w_j.max()) <= 0.40 + 1e-12
    for lbl in ("I0", "I1", "I2"):
        assert sum(w_j[i] for i, s in enumerate(sel6) if ind6[s] == lbl) <= 0.40 + 1e-12
    for cid in ("C0", "C1", "C2"):
        assert sum(w_j[i] for i, s in enumerate(sel6) if clu6[s] == cid) <= 0.40 + 1e-12


def test_portfolio_beta_extreme_returns_no_runtime_warning() -> None:
    d = pd.bdate_range("2015-01-01", periods=1500)
    br = pd.Series(np.sin(np.arange(1500)) * 0.01, index=d)

    res_crash = audit_portfolio_beta_exposure(pd.Series(-0.90, index=d), br)
    assert all(np.isfinite([res_crash.cagr, res_crash.max_dd, res_crash.calmar, res_crash.beta]))
    assert not res_crash.passed

    res_boom = audit_portfolio_beta_exposure(pd.Series(4.0, index=d), br)
    assert all(np.isfinite([res_boom.cagr, res_boom.max_dd, res_boom.calmar, res_boom.beta]))


def test_stock_cluster_zero_vol_collinear_and_all_nan_holiday_row() -> None:
    d = pd.bdate_range("2023-01-02", periods=40)
    syms = [f"S{i:02d}" for i in range(10)]
    cl = DeterministicStockClusterer(StockClusterConfig(lookback_days=30, n_clusters=3, use_ledoit_wolf=True))

    snap_zero = cl.fit_asof(pd.DataFrame(0.0, index=d, columns=syms), d[-1])
    assert snap_zero.n_clustered_stocks == 0
    assert all(v == UNCLUSTERED_LABEL for v in snap_zero.cluster_map.values())

    base = np.linspace(-0.02, 0.02, 40)
    df_col = pd.DataFrame({s: base for s in syms}, index=d)
    df_col.iloc[15] = np.nan  # all-NaN market holiday row must not emit RuntimeWarning
    snap_hol = cl.fit_asof(df_col, d[-1])
    assert snap_hol.n_clustered_stocks == 10


# ---------------------------------------------------------------------------
# 2. Strict Causality & State-Machine Same-Date Idempotency
# ---------------------------------------------------------------------------


def test_governor_warmup_caps_and_same_date_idempotency() -> None:
    fids = [f"A{i}" for i in range(8)] + ["B0", "B1"]
    metas = [FactorMeta(f, "FAM_A" if f.startswith("A") else "FAM_B") for f in fids]
    cfg = UnifiedGovernorConfig(
        weight_mode="causal_shrunk_ir",
        horizon_days=5,
        factor_cap=0.25,
        family_cap=0.50,
        ema_alpha=0.25,
    )
    gov = UnifiedAlphaGovernor(metas, cfg)
    signal_days = list(range(0, 200, 5))
    rng = np.random.default_rng(17)
    long_df = pd.DataFrame(rng.normal(0.02, 0.05, size=(len(signal_days), len(fids))), columns=fids)
    veto_df = pd.DataFrame(rng.normal(0.01, 0.05, size=(len(signal_days), len(fids))), columns=fids)

    # Warmup (< 6 obs) must STILL satisfy family_cap=0.50 and factor_cap=0.25
    wl_warm, _, _ = gov.compute_causal_weights(t=10, signal_days=signal_days, long_ex_df=long_df, veto_ex_df=veto_df)
    assert float(wl_warm[[f for f in fids if f.startswith("A")]].sum()) <= 0.50 + 1e-12
    assert float(wl_warm.max()) <= 0.25 + 1e-12

    # Advance to t=100 then t=110; calling t=110 twice must be bit-for-bit idempotent
    gov.compute_causal_weights(t=100, signal_days=signal_days, long_ex_df=long_df, veto_ex_df=veto_df)
    wl_1, wv_1, _ = gov.compute_causal_weights(t=110, signal_days=signal_days, long_ex_df=long_df, veto_ex_df=veto_df)
    wl_2, wv_2, _ = gov.compute_causal_weights(t=110, signal_days=signal_days, long_ex_df=long_df, veto_ex_df=veto_df)
    pd.testing.assert_series_equal(wl_1, wl_2, check_exact=True)
    pd.testing.assert_series_equal(wv_1, wv_2, check_exact=True)


def test_lifecycle_manager_same_date_idempotency() -> None:
    lm = LifecycleManager(
        config=LifecycleConfig(min_active_periods=2, cooldown_periods=2, shadow_periods=2),
        initial_states={"g1": FactorState.ACTIVE},
    )
    bad = pd.DataFrame({"ewm_icir": [-0.30]}, index=["g1"])
    # Day 1 called 3 times -> must stay dwell=1 (ACTIVE), NOT demote to COOLDOWN
    for _ in range(3):
        lm.update_states("2025-01-02", bad)
    assert lm.get_state("g1") == FactorState.ACTIVE
    assert lm.periods_in_state["g1"] == 1
    assert len(lm.history) == 0

    # Day 2 -> demotes to COOLDOWN; calling Day 2 again stays identical with single history entry
    lm.update_states("2025-01-03", bad)
    assert lm.get_state("g1") == FactorState.COOLDOWN
    hist_len = len(lm.history)
    lm.update_states("2025-01-03", bad)
    assert lm.get_state("g1") == FactorState.COOLDOWN
    assert len(lm.history) == hist_len


def test_stock_cluster_and_staggered_executor_same_date_idempotency() -> None:
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2023-01-02", periods=60)
    syms = [f"S{i:02d}" for i in range(16)]
    ret = pd.DataFrame(rng.normal(0.0, 0.015, size=(60, 16)), index=dates, columns=syms)

    cl = DeterministicStockClusterer(
        StockClusterConfig(lookback_days=30, n_clusters=4, hysteresis_confirm_steps=2, ari_drift_threshold=-1.0)
    )
    snap1 = cl.fit_asof(ret, dates[45])
    snap2a = cl.fit_asof(ret, dates[50], prev_cluster_map=snap1.cluster_map)
    pending_after_a = dict(cl._pending_migrations)
    snap2b = cl.fit_asof(ret, dates[50], prev_cluster_map=snap1.cluster_map)
    assert snap2a.cluster_map == snap2b.cluster_map
    assert cl._pending_migrations == pending_after_a

    # DualHorizonStaggeredExecutor.step same day_index idempotency
    ind_map = {s: f"I{i % 4}" for i, s in enumerate(syms)}
    scores1 = pd.Series(np.linspace(1.0, 0.0, 16), index=syms)
    scores2 = pd.Series(np.linspace(0.0, 1.0, 16), index=syms)
    ex = DualHorizonStaggeredExecutor(
        [(SleeveExecutionConfig(name="s1", horizon_days=10, n_tranches=2, top_k=6, factor_half_life_days=20.0), 1.0)],
        overlay=ExecutionOverlay1d(),
    )
    ex.step(0, {"s1": scores1}, ind_map)
    w_5a = ex.step(5, {"s1": scores2}, ind_map)
    tranches_5a = ex.get_tranche_holdings("s1")
    w_5b = ex.step(5, {"s1": scores2}, ind_map)
    assert w_5a == w_5b
    assert ex.get_tranche_holdings("s1") == tranches_5a


# ---------------------------------------------------------------------------
# 3. Input Contracts, Timezone / NaT / Duplicate / Tie-Breaking Guards
# ---------------------------------------------------------------------------


def test_timezone_nat_and_duplicate_guards_across_modules() -> None:
    tz_dates = pd.date_range("2024-01-01", periods=10, freq="B", tz="UTC")
    mixed_tz_idx = pd.Index(
        [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2024, 1, 2)]
    )
    nat_dates = pd.DatetimeIndex(["2024-01-01", "NaT", "2024-01-03"])

    # shrunk_ir_weights rejects tz-aware, mixed-tz, NaT
    for bad_idx in (tz_dates, mixed_tz_idx, nat_dates):
        with pytest.raises(ValueError):
            shrunk_ir_weights(pd.DataFrame({"a": np.ones(len(bad_idx)), "b": np.ones(len(bad_idx))}, index=bad_idx), max_weight=0.6)

    # crowding rejects tz-aware, NaT, and NaT/tz-aware asof_date
    good_dates = pd.bdate_range("2024-01-01", periods=10)
    good_df = pd.DataFrame({"f1": np.arange(10, dtype=float)}, index=good_dates)
    with pytest.raises(ValueError):
        compute_causal_crowding_percentile(good_df, asof_date=pd.NaT)
    with pytest.raises(ValueError):
        compute_causal_crowding_percentile(good_df, asof_date=pd.Timestamp("2024-01-05", tz="UTC"))
    with pytest.raises(ValueError):
        compute_causal_crowding_percentile(pd.DataFrame({"f1": np.ones(10)}, index=tz_dates), asof_date="2024-01-05")

    # DeterministicStockClusterer rejects tz-aware and NaT
    cl = DeterministicStockClusterer(StockClusterConfig(lookback_days=20, n_clusters=2))
    with pytest.raises(ValueError):
        cl.fit_asof(pd.DataFrame({"A": np.ones(10), "B": np.ones(10)}, index=tz_dates), "2024-01-10")
    with pytest.raises(ValueError):
        cl.fit_asof(pd.DataFrame({"A": np.ones(10), "B": np.ones(10)}, index=good_dates), pd.NaT)

    # portfolio_beta rejects tz-aware and NaT
    s_tz = pd.Series(np.ones(10) * 0.01, index=tz_dates)
    with pytest.raises(ValueError):
        audit_portfolio_beta_exposure(s_tz, s_tz)

    # WardClusterResidualizer rejects tz-aware
    res = WardClusterResidualizer(WardResidualizerConfig(lookback_days=20, n_clusters=2))
    df_tz = pd.DataFrame({"A": np.ones(10), "B": np.ones(10)}, index=tz_dates)
    with pytest.raises(ValueError):
        res.fit_transform_panel(df_tz, df_tz)

    # conditional_regime rejects mixed-tz object index
    with pytest.raises(ValueError):
        evaluate_conditional_regime(
            "f1",
            pd.Series([0.1, 0.2], index=mixed_tz_idx),
            pd.Series(["RISK_ON", "NEUTRAL"], index=mixed_tz_idx),
            ["RISK_ON"],
        )

    # Governor rejects duplicate signal_days & duplicate factor columns
    gov = UnifiedAlphaGovernor([FactorMeta("f1", "FAM1")], UnifiedGovernorConfig(weight_mode="causal_shrunk_ir"))
    df_ex = pd.DataFrame({"f1": [0.01, 0.02]})
    with pytest.raises(ValueError, match="duplicate day"):
        gov.compute_causal_weights(t=50, signal_days=[1, 1], long_ex_df=df_ex, veto_ex_df=df_ex)
    df_dup_col = pd.DataFrame([[0.01, 0.02]], columns=["f1", "f1"])
    with pytest.raises(ValueError, match="duplicate factor columns"):
        gov.compute_causal_weights(t=50, signal_days=[1], long_ex_df=df_dup_col, veto_ex_df=df_dup_col)

    # Crowding tie-breaking is row-order invariant
    tied_a = pd.DataFrame({"f1": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=["S1", "S2", "S3", "S4", "S5", "S6"])
    tied_b = tied_a.iloc[::-1]
    to = pd.Series({"S1": 1.0, "S2": 2.0, "S3": 3.0, "S4": 4.0, "S5": 5.0, "S6": 6.0})
    r_a = compute_cross_sectional_crowding_raw(tied_a, turnover_series=to, cfg=CrowdingConfig(top_pct=0.34))
    r_b = compute_cross_sectional_crowding_raw(tied_b, turnover_series=to, cfg=CrowdingConfig(top_pct=0.34))
    pd.testing.assert_series_equal(r_a, r_b, check_exact=True)


def test_contracts_strict_fail_closed_fields() -> None:
    with pytest.raises(TypeError, match="target_regimes"):
        FactorMeta("f1", "FAM1", target_regimes=[123])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="conditional_icir_by_regime"):
        FactorMeta("f1", "FAM1", conditional_icir_by_regime=["not_a_map"])  # type: ignore[arg-type]

    bad_manifest = {
        "schema_version": SCHEMA_VERSION_MANIFEST_V1,
        "factor_compute_commit": "abc1111",
        "factor_evaluation_commit": "def1111",
        "generated_at": "2026-12-26T00:00:00Z",
        "factors": {
            "f1": {
                "route": "REGIME_SCOPED",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
                "valid_regime": 12345,
            }
        },
    }
    bad_manifest["manifest_sha256"] = compute_manifest_sha256(bad_manifest)
    with pytest.raises(TypeError, match="valid_regime"):
        load_factor_metas_from_manifest(bad_manifest)


# ---------------------------------------------------------------------------
# 4. Full-Repo Determinism & AST Guards (allow_nan=False, Seeded RNG, Zero Cross-Repo)
# ---------------------------------------------------------------------------


def _iter_src_files() -> list[pathlib.Path]:
    return sorted(p for p in SRC_PKG.rglob("*.py") if "__pycache__" not in p.parts)


def test_ast_all_json_dumps_enforce_allow_nan_false() -> None:
    """Every json.dumps call in src/alpha_governor must explicitly pass allow_nan=False."""
    offenders: list[str] = []
    for path in _iter_src_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "dumps"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                allow_nan_kw = [kw for kw in node.keywords if kw.arg == "allow_nan"]
                if not allow_nan_kw or not (
                    isinstance(allow_nan_kw[0].value, ast.Constant)
                    and allow_nan_kw[0].value.value is False
                ):
                    offenders.append(f"{rel}:{node.lineno}: json.dumps without allow_nan=False")
    assert not offenders, "Unsafe json.dumps calls found:\n" + "\n".join(offenders)


def test_ast_no_unseeded_random_calls_in_src() -> None:
    """Zero global RNG calls; any default_rng() call must pass an explicit seed."""
    offenders: list[str] = []
    for path in _iter_src_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "random":
                        offenders.append(f"{rel}:{node.lineno}: import random")
            elif isinstance(node, ast.ImportFrom) and node.module == "random":
                offenders.append(f"{rel}:{node.lineno}: from random import ...")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "default_rng":
                    if not node.args and not any(kw.arg == "seed" for kw in node.keywords):
                        offenders.append(f"{rel}:{node.lineno}: unseeded default_rng()")
                elif (
                    isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "random"
                    and node.func.attr in ("seed", "rand", "randn", "randint", "normal", "uniform", "choice", "permutation")
                ):
                    offenders.append(f"{rel}:{node.lineno}: global np.random.{node.func.attr}()")
    assert not offenders, "Unseeded/global RNG usage found:\n" + "\n".join(offenders)


def test_ast_zero_cross_repo_imports_in_src() -> None:
    """Enforce AGENTS.md standalone boundary: zero imports from sibling quant repos."""
    forbidden = (
        "factor_evaluation",
        "factor_compute",
        "qsearch",
        "strategy_evaluation",
        "factor_portfolio_engine",
        "short_alpha_admission",
        "analysis_v2",
    )
    offenders: list[str] = []
    for path in _iter_src_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == f or mod.startswith(f"{f}.") for f in forbidden):
                    offenders.append(f"{rel}:{node.lineno}: from {mod} import ...")
    assert not offenders, "Cross-repo imports found:\n" + "\n".join(offenders)


def test_conditional_regime_to_dict_json_strict_allow_nan_false() -> None:
    d = pd.bdate_range("2022-01-03", periods=40)
    res = evaluate_conditional_regime(
        "f_deg",
        pd.Series(0.0, index=d),
        pd.Series(["RISK_ON"] * 20 + ["NEUTRAL"] * 20, index=d),
        ["RISK_ON"],
    )
    serialized = json.dumps(res.to_dict(), allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def test_round4_extreme_scale_zero_runtime_warning_and_overlay_guards() -> None:
    """Extreme 1e200/1e308 inputs across numerics, audit, clustering, regime, and overlay."""
    from alpha_governor._numerics import is_constant_1d
    from alpha_governor.audit.portfolio_beta import audit_portfolio_beta_exposure
    from alpha_governor.clustering.stock_cluster import (
        DeterministicStockClusterer,
        residualize_returns_ols,
    )
    from alpha_governor.execution.overlay import ExecutionOverlay1d
    from alpha_governor.governance.conditional_regime import evaluate_conditional_regime

    assert is_constant_1d(np.array([1e200, 2e200])) is False
    assert is_constant_1d(np.array([1e200, 1e200])) is True

    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    res_pb1 = audit_portfolio_beta_exposure(
        pd.Series(np.linspace(1e200, 2e200, 80), index=idx),
        pd.Series(np.linspace(-0.01, 0.02, 80), index=idx),
    )
    assert math.isfinite(res_pb1.sharpe) and math.isfinite(res_pb1.beta)

    res_pb2 = audit_portfolio_beta_exposure(
        pd.Series(np.linspace(-0.01, 0.02, 80), index=idx),
        pd.Series(np.linspace(1e200, 2e200, 80), index=idx),
    )
    assert math.isfinite(res_pb2.sharpe) and math.isfinite(res_pb2.beta)

    rng = np.random.default_rng(7)
    resid = residualize_returns_ols(
        rng.normal(0.0, 0.01, (20, 10)),
        industry_labels=["I0"] * 5 + ["I1"] * 5,
        log_circ_mv=np.linspace(1e200, 2e200, 10),
    )
    assert np.all(np.isfinite(resid))

    df_huge = pd.DataFrame(
        rng.uniform(-1e200, 1e200, (80, 10)),
        index=idx,
        columns=[f"S{i}" for i in range(10)],
    )
    snap = DeterministicStockClusterer().fit_asof(df_huge, idx[-1])
    assert len(snap.cluster_map) == 10

    cond = evaluate_conditional_regime(
        factor_name="f_huge",
        ic_series=pd.Series(np.linspace(1e200, 2e200, 80), index=idx),
        regime_series=pd.Series(["TREND"] * 40 + ["RANGE"] * 40, index=idx),
        target_regimes=["TREND"],
    )
    assert math.isfinite(cond.conditional_icir_by_regime["TREND"])

    ward = WardClusterResidualizer(WardResidualizerConfig())
    out_ward = ward.residualize_cross_section(
        pd.Series({"A": 1e200, "B": 2e200, "C": 3e200, "D": 4e200}),
        {"A": "C0", "B": "C0", "C": "C1", "D": "C1"},
    )
    assert np.all(np.isfinite(out_ward.to_numpy(dtype=np.float64)))

    ov = ExecutionOverlay1d()
    with pytest.raises(TypeError):
        ov.get_vetoed_candidates(pd.Series({"A": True, "B": False}))
    with pytest.raises(TypeError):
        ov.adjust_buy_scores(pd.Series({"A": True, "B": False}), pd.Series({"A": 1.0, "B": 2.0}))

    adj, _ = ov.adjust_buy_scores(
        pd.Series({"A": 1e200, "B": 2e200, "C": 3e200}),
        pd.Series({"A": 0.1, "B": 0.5, "C": 0.9}),
    )
    assert np.all(np.isfinite(adj.dropna().to_numpy(dtype=np.float64)))

    exec_w = ov.reconcile_execution(
        target_weights={"A": 1e308, "B": 1e308},
        current_weights={},
        tradable_mask=pd.Series({"A": True, "B": True}),
    )
    assert math.isclose(sum(exec_w.values()), 1.0, abs_tol=1e-9)


def test_round5_randomized_cap_fuzzing_and_subnormal_overflow_guards() -> None:
    """Randomized invariant fuzzing (200+200 trials) plus 1e308/bool/subnormal guards."""
    from alpha_governor.clustering.stock_cluster import neutralize_by_group

    with pytest.raises(TypeError):
        neutralize_by_group(
            pd.DataFrame({"f1": [True, False, True, False]}, index=["A", "B", "C", "D"]),
            {"A": "G1", "B": "G1", "C": "G2", "D": "G2"},
            min_group_size=2,
        )

    w_huge = project_dual_group_weight_caps(
        np.array([1e308, 1e308, 1e308, 1e308]),
        ["A", "B", "C", "D"],
        {"A": "I1", "B": "I1", "C": "I2", "D": "I2"},
        {"A": "C1", "B": "C2", "C": "C1", "D": "C2"},
        0.5,
        0.5,
        0.5,
        0.5,
    )
    assert np.all(np.isfinite(w_huge))
    assert math.isclose(float(w_huge.sum()), 1.0, abs_tol=1e-9)

    rng = np.random.default_rng(2026)
    for _ in range(200):
        n = int(rng.integers(1, 15))
        fcap = float(rng.uniform(0.05, 0.8))
        famcap = float(rng.uniform(fcap, 1.0))
        n_fam = int(rng.integers(1, min(n, 6) + 1))
        fams = {f"f{i}": f"C{i % n_fam}" for i in range(n)}
        raw = pd.Series(
            {f"f{i}": float(rng.choice([0.0, -1.0, 1e-15, rng.uniform(0.0, 10.0), 1e200])) for i in range(n)}
        )
        w = project_capped_weights(raw, fams, factor_cap=fcap, family_cap=famcap)
        vals = [float(v) for v in w.values]
        assert all(math.isfinite(v) and v >= -1e-12 for v in vals)
        assert abs(sum(vals) - 1.0) <= 1e-9
        fam_counts: dict[str, int] = {}
        for k in raw.index:
            fam_counts[fams[k]] = fam_counts.get(fams[k], 0) + 1
        if sum(min(famcap, cnt * fcap) for cnt in fam_counts.values()) >= 1.0 - 1e-12:
            assert max(vals) <= fcap + 1e-9
            fam_sums: dict[str, float] = {}
            for k, v in w.items():
                fam_sums[fams[str(k)]] = fam_sums.get(fams[str(k)], 0.0) + float(v)
            assert max(fam_sums.values()) <= famcap + 1e-9

    for _ in range(200):
        n = int(rng.integers(2, 20))
        syms = [f"S{i}" for i in range(n)]
        raw_w = rng.uniform(0.0, 10.0, n)
        ind_map = {s: f"I{int(rng.integers(0, 4))}" for s in syms}
        clu_map = {s: f"C{int(rng.integers(0, 4))}" for s in syms}
        sc_cap = float(rng.uniform(0.05, 0.5))
        ind_cap = float(rng.uniform(sc_cap, 0.8))
        clu_cap = float(rng.uniform(sc_cap, 0.8))
        w = project_dual_group_weight_caps(
            raw_w,
            syms,
            ind_map,
            clu_map,
            max_single_weight=sc_cap,
            industry_cap=ind_cap,
            cluster_cap=clu_cap,
            unclustered_cap=clu_cap,
        )
        eff_single = max(sc_cap, 1.0 / n)
        assert np.all(np.isfinite(w)) and not (w < -1e-12).any()
        assert float(w.sum()) <= 1.0 + 1e-9
        assert float(w.max()) <= eff_single + 1e-9
        ind_sums: dict[str, float] = {}
        clu_sums: dict[str, float] = {}
        for s, v in zip(syms, w, strict=True):
            ind_sums[ind_map[s]] = ind_sums.get(ind_map[s], 0.0) + float(v)
            clu_sums[clu_map[s]] = clu_sums.get(clu_map[s], 0.0) + float(v)
        if len(ind_sums) * ind_cap >= 1.0 - 1e-9:
            assert max(ind_sums.values()) <= ind_cap + 1e-9
        if len(clu_sums) * clu_cap >= 1.0 - 1e-9:
            assert max(clu_sums.values()) <= clu_cap + 1e-9


def test_round6_overlay_overflow_and_lifecycle_monotonic_guards() -> None:
    """Round 6 regressions: overlay float-max saturation and lifecycle backward-date rejection."""
    ov = ExecutionOverlay1d()
    adj1, _ = ov.adjust_buy_scores(
        pd.Series({"A": 1.0e308, "B": 1.4e308, "C": 1.7e308}),
        pd.Series({"A": 0.1, "B": 0.5, "C": 0.9}),
    )
    assert np.all(np.isfinite(adj1.dropna().to_numpy(dtype=np.float64)))

    adj2, _ = ov.adjust_buy_scores(
        pd.Series({"A": 1.7e308, "B": -1.7e308, "C": 0.0}),
        pd.Series({"A": 0.9, "B": 0.5, "C": 0.1}),
    )
    assert np.all(np.isfinite(adj2.dropna().to_numpy(dtype=np.float64)))

    lm = LifecycleManager(LifecycleConfig())
    m_df = pd.DataFrame({"icir": [0.5, 0.2]}, index=["f1", "f2"])
    s1 = lm.update_states("2025-01-10", m_df)
    s2 = lm.update_states("2025-01-10", m_df)
    assert s1 == s2
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        lm.update_states("2025-01-05", m_df)


@pytest.mark.parametrize("cap", [1e-14, 1e-310])
def test_relaxed_tiny_caps_preserve_total_weight(cap: float) -> None:
    raw = pd.Series([1.0, 1.0], index=["A", "B"])
    with pytest.warns(UserWarning, match="infeasible"):
        result = project_capped_weights(raw, {}, factor_cap=cap)
    np.testing.assert_allclose(result.to_numpy(), [0.5, 0.5])
