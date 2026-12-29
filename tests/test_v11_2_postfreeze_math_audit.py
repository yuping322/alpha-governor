"""Post-freeze mathematical correctness, causality, and dual-cap invariance audit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from alpha_governor.clustering.stock_cluster import (
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
    compute_adjusted_rand_index,
    residualize_returns_ols,
)
from alpha_governor.contracts import FactorMeta
from alpha_governor.governance.conditional_regime import (
    ConditionalRegimeConfig,
    evaluate_conditional_regime,
)
from alpha_governor.governance.crowding import (
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)
from alpha_governor.governance.governor import (
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
)
from alpha_governor.governance.weights import (
    _enforce_simplex_caps,
    project_capped_weights,
    shrunk_ir_weights,
)


def _reference_slsqp_simplex_caps(
    w_init: np.ndarray,
    active_mask: np.ndarray,
    f2fam: np.ndarray,
    n_fam: int,
    factor_cap: float,
    family_cap: float,
) -> tuple[bool, np.ndarray]:
    """Independent SLSQP reference solver verifying feasibility and constraint satisfaction."""
    n = len(w_init)
    idx = np.flatnonzero(active_mask)
    if idx.size == 0:
        return True, np.zeros(n, dtype=np.float64)
    max_cap = sum(
        min(int(np.sum((f2fam == f) & active_mask)) * factor_cap, family_cap)
        for f in range(n_fam)
    )
    if max_cap < 1.0 - 1e-9:
        return False, np.zeros(n, dtype=np.float64)

    w0 = np.maximum(np.where(np.isfinite(w_init[idx]), w_init[idx], 0.0), 0.0)
    w0 = (w0 / w0.sum()) if w0.sum() > 1e-12 else (np.ones(idx.size) / idx.size)
    bounds = [(0.0, factor_cap) for _ in range(idx.size)]
    cons: list[dict[str, object]] = [{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)}]
    for f in range(n_fam):
        pos = np.flatnonzero(f2fam[idx] == f)
        if pos.size > 0:
            cons.append({"type": "ineq", "fun": lambda x, p=pos: float(family_cap - np.sum(x[p]))})
    res = minimize(
        lambda x: 0.5 * float(np.sum((x - w0) ** 2)),
        x0=np.full(idx.size, 1.0 / idx.size),
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 400},
    )
    out = np.zeros(n, dtype=np.float64)
    out[idx] = res.x
    return bool(res.success), out


def test_counterexample_simplex_caps_sanitizes_nan_inf_inputs() -> None:
    """Bug 1A: _enforce_simplex_caps must never produce NaN/Inf or RuntimeWarning on non-finite w."""
    active = np.array([True, True, True, True])
    f2fam = np.array([0, 0, 1, 1], dtype=np.int32)

    for bad_w in (
        np.array([np.nan, 0.5, 0.5, 0.2]),
        np.array([np.inf, 0.5, 0.5, 0.2]),
        np.array([-np.inf, np.nan, np.inf, 0.0]),
    ):
        out = _enforce_simplex_caps(bad_w, active, f2fam, 2, factor_cap=0.40, family_cap=0.60)
        assert np.all(np.isfinite(out))
        assert np.all(out >= 0.0)
        assert float(out.sum()) == pytest.approx(1.0, abs=1e-12)
        assert float(out.max()) <= 0.40 + 1e-12
        assert float(out[:2].sum()) <= 0.60 + 1e-12
        assert float(out[2:].sum()) <= 0.60 + 1e-12


def test_counterexample_simplex_caps_family_index_permutation_invariance() -> None:
    """Bug 1B: _enforce_simplex_caps must be invariant to family index relabeling."""
    rng = np.random.default_rng(12345)
    for _ in range(250):
        n = int(rng.integers(4, 16))
        n_fam = int(rng.integers(3, min(7, n) + 1))
        f2fam = rng.integers(0, n_fam, size=n).astype(np.int32)
        active = np.ones(n, dtype=bool)
        factor_cap = 0.25
        family_cap = 0.40
        max_cap = sum(
            min(int(np.sum((f2fam == f) & active)) * factor_cap, family_cap)
            for f in range(n_fam)
        )
        if max_cap < 1.0 + 1e-4:
            continue
        w_raw = rng.exponential(2.0, size=n)
        w1 = _enforce_simplex_caps(w_raw, active, f2fam, n_fam, factor_cap, family_cap)
        fperm = rng.permutation(n_fam)
        w2 = _enforce_simplex_caps(w_raw, active, fperm[f2fam], n_fam, factor_cap, family_cap)
        np.testing.assert_allclose(w1, w2, atol=1e-10)


def test_randomized_simplex_caps_feasible_and_infeasible_vs_reference() -> None:
    """Randomized stress test of feasible/infeasible dual-cap constraints & independent SLSQP check."""
    rng = np.random.default_rng(202612)
    feasible_checked = 0
    infeasible_checked = 0

    for trial in range(400):
        n = int(rng.integers(2, 18))
        n_fam = int(rng.integers(1, min(7, n) + 1))
        f2fam = rng.integers(0, n_fam, size=n).astype(np.int32)
        active = rng.random(n) > 0.25
        if not np.any(active):
            active[0] = True
        factor_cap = float(rng.uniform(0.08, 0.55))
        family_cap = float(rng.uniform(0.10, 0.65))
        w_raw = rng.exponential(1.5, size=n)
        if trial % 4 == 0:
            w_raw[rng.random(n) < 0.6] = 0.0

        max_cap = sum(
            min(int(np.sum((f2fam == f) & active)) * factor_cap, family_cap)
            for f in range(n_fam)
        )
        if max_cap >= 1.0 + 1e-6:
            w_out = _enforce_simplex_caps(w_raw, active, f2fam, n_fam, factor_cap, family_cap)
            assert np.all(np.isfinite(w_out))
            assert np.all(w_out >= -1e-12)
            assert np.all(w_out[~active] == 0.0)
            assert float(w_out.sum()) == pytest.approx(1.0, abs=1e-10)
            assert float(w_out.max()) <= factor_cap + 1e-10
            for f in range(n_fam):
                assert float(w_out[(f2fam == f) & active].sum()) <= family_cap + 1e-10

            # Factor permutation invariance
            perm = rng.permutation(n)
            w_p = _enforce_simplex_caps(
                w_raw[perm], active[perm], f2fam[perm], n_fam, factor_cap, family_cap
            )
            np.testing.assert_allclose(w_out, w_p[np.argsort(perm)], atol=1e-10)

            # Independent reference solver confirms feasibility on a subset
            if feasible_checked < 40:
                ok, ref_w = _reference_slsqp_simplex_caps(
                    w_raw, active, f2fam, n_fam, factor_cap, family_cap
                )
                assert ok
                assert float(ref_w.sum()) == pytest.approx(1.0, abs=1e-7)
            feasible_checked += 1
        elif max_cap < 1.0 - 1e-6:
            with pytest.warns(UserWarning, match="infeasible caps"):
                w_out = _enforce_simplex_caps(w_raw, active, f2fam, n_fam, factor_cap, family_cap)
            assert np.all(np.isfinite(w_out))
            assert np.all(w_out >= -1e-12)
            assert np.all(w_out[~active] == 0.0)
            assert float(w_out.sum()) == pytest.approx(1.0, abs=1e-10)
            scale = 1.0 / max(max_cap, 1e-12)
            assert float(w_out.max()) <= min(1.0, factor_cap * scale) + 1e-9
            for f in range(n_fam):
                assert float(w_out[(f2fam == f) & active].sum()) <= min(1.0, family_cap * scale) + 1e-9
            infeasible_checked += 1

    assert feasible_checked >= 100
    assert infeasible_checked >= 30


def test_counterexample_governor_warmup_enforces_family_and_factor_caps() -> None:
    """Bug 2: causal_shrunk_ir warmup weights must satisfy factor_cap and family_cap."""
    metas = [FactorMeta(f"m{i}", "mom", base_weight=1.0, gate6_pass=True) for i in range(8)] + [
        FactorMeta("v1", "val", base_weight=1.0, gate6_pass=True),
        FactorMeta("q1", "qual", base_weight=1.0, gate6_pass=True),
        FactorMeta("s1", "size", base_weight=1.0, gate6_pass=True),
        FactorMeta("l1", "liq", base_weight=1.0, gate6_pass=True),
    ]
    gov = UnifiedAlphaGovernor(
        metas,
        UnifiedGovernorConfig(weight_mode="causal_shrunk_ir", factor_cap=0.25, family_cap=0.30),
    )
    df_ex = pd.DataFrame({m.factor_id: [0.02] * 3 for m in metas})
    with pytest.warns(UserWarning, match="warmup"):
        wl, wv, _ = gov.compute_causal_weights(
            t=30, signal_days=[0, 1, 2], long_ex_df=df_ex, veto_ex_df=df_ex
        )
    for w in (wl, wv):
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-10)
        assert float(w.max()) <= 0.25 + 1e-10
        assert sum(float(w[f"m{i}"]) for i in range(8)) <= 0.30 + 1e-10


def test_counterexample_governor_empty_pool_resets_stale_ema_state() -> None:
    """Bug 3: an empty active factor pool must clear stale EMA prev_long/prev_veto state."""
    metas = [FactorMeta(f"f{i}", f"fam{i}", base_weight=1.0, gate6_pass=True) for i in range(4)]
    cfg = UnifiedGovernorConfig(
        weight_mode="causal_shrunk_ir", factor_cap=0.50, family_cap=0.50, horizon_days=5
    )
    sig_days = list(range(30))
    df1 = pd.DataFrame({"f0": [0.10] * 30, "f1": [0.01] * 30, "f2": [0.01] * 30, "f3": [0.01] * 30})
    df2 = pd.DataFrame({"f0": [0.01] * 30, "f1": [0.10] * 30, "f2": [0.01] * 30, "f3": [0.01] * 30})

    gov = UnifiedAlphaGovernor(metas, cfg)
    gov.compute_causal_weights(t=20, signal_days=sig_days, long_ex_df=df1, veto_ex_df=df1)
    with pytest.warns(UserWarning, match="no live factors"):
        wl0, wv0, _ = gov.compute_causal_weights(
            t=21, signal_days=sig_days, long_ex_df=df1, veto_ex_df=df1, active_ids=[]
        )
    assert float(wl0.sum()) == 0.0 and float(wv0.sum()) == 0.0

    wl_resumed, wv_resumed, _ = gov.compute_causal_weights(
        t=22, signal_days=sig_days, long_ex_df=df2, veto_ex_df=df2
    )
    gov_fresh = UnifiedAlphaGovernor(metas, cfg)
    wl_fresh, wv_fresh, _ = gov_fresh.compute_causal_weights(
        t=22, signal_days=sig_days, long_ex_df=df2, veto_ex_df=df2
    )
    np.testing.assert_allclose(wl_resumed.to_numpy(), wl_fresh.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(wv_resumed.to_numpy(), wv_fresh.to_numpy(), atol=1e-12)


def test_counterexample_crowding_tie_breaking_is_permutation_invariant() -> None:
    """Bug 4: compute_cross_sectional_crowding_raw must break factor ties by symbol, not row order."""
    f_tie = pd.DataFrame(
        {"f1": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        index=[f"S{i}" for i in range(10)],
    )
    to_s = pd.Series(np.arange(1, 11, dtype=float), index=[f"S{i}" for i in range(10)])
    base = compute_cross_sectional_crowding_raw(f_tie, turnover_series=to_s)
    rev = compute_cross_sectional_crowding_raw(f_tie.iloc[::-1], turnover_series=to_s)
    np.testing.assert_allclose(base.to_numpy(), rev.to_numpy(), atol=1e-12)

    rng = np.random.default_rng(17)
    for _ in range(10):
        perm = rng.permutation(f_tie.index)
        cur = compute_cross_sectional_crowding_raw(f_tie.loc[perm], turnover_series=to_s)
        np.testing.assert_allclose(base.to_numpy(), cur.to_numpy(), atol=1e-12)


def test_counterexample_conditional_regime_rejects_bool_regime_labels() -> None:
    """Bug 5: regime_series containing bool or np.bool_ must raise TypeError, not become 'TRUE'."""
    dates = pd.bdate_range("2020-01-02", periods=30)
    ic = pd.Series(np.linspace(-0.02, 0.05, 30), index=dates)

    reg_bool_obj = pd.Series(["RISK_ON", True, "RISK_OFF"] * 10, index=dates, dtype=object)
    with pytest.raises(TypeError, match="not bool"):
        evaluate_conditional_regime(
            "f_bool_obj", ic, reg_bool_obj, ["RISK_ON"], config=ConditionalRegimeConfig(permutation_trials=20)
        )

    reg_npbool_obj = pd.Series(["RISK_ON", np.bool_(False), "RISK_OFF"] * 10, index=dates, dtype=object)
    with pytest.raises(TypeError, match="not bool"):
        evaluate_conditional_regime(
            "f_npbool", ic, reg_npbool_obj, ["RISK_ON"], config=ConditionalRegimeConfig(permutation_trials=20)
        )

    reg_bool_dtype = pd.Series([True, False] * 15, index=dates, dtype=bool)
    with pytest.raises(TypeError, match="not bool"):
        evaluate_conditional_regime(
            "f_bool_dt", ic, reg_bool_dtype, ["RISK_ON"], config=ConditionalRegimeConfig(permutation_trials=20)
        )


def test_counterexample_clustering_bool_mv_and_duplicate_market_dates() -> None:
    """Bug 6: residualize_returns_ols rejects bool log_circ_mv; fit_asof rejects duplicate market_returns dates."""
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.02, (30, 6))
    with pytest.raises(TypeError, match="bool"):
        residualize_returns_ols(
            rets,
            log_circ_mv=np.array([True, False, True, False, True, False]),  # type: ignore[arg-type]
        )

    dates = pd.bdate_range("2022-01-03", periods=40)
    df = pd.DataFrame(rng.normal(0.0, 0.02, (40, 6)), index=dates, columns=[f"S{i}" for i in range(6)])
    mkt = df.mean(axis=1)
    mkt_dup = pd.concat([mkt, pd.Series([0.05], index=[dates[5]])])
    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=30, n_clusters=3))
    with pytest.raises(ValueError, match="duplicate date"):
        clusterer.fit_asof(df, dates[-1], market_returns=mkt_dup)


def test_clustering_and_weights_full_determinism_causality_and_edge_invariants() -> None:
    """End-to-end determinism, permutation invariance, future-truncation causality, and edge cases."""
    rng = np.random.default_rng(2027)
    dates = pd.bdate_range("2022-01-03", periods=140)
    syms = [f"S{i:02d}" for i in range(18)]
    g1 = rng.normal(0, 0.02, (140, 1))
    g2 = rng.normal(0, 0.02, (140, 1))
    g3 = rng.normal(0, 0.02, (140, 1))
    df = pd.DataFrame(
        np.hstack([
            g1 + rng.normal(0, 0.004, (140, 6)),
            g2 + rng.normal(0, 0.004, (140, 6)),
            g3 + rng.normal(0, 0.004, (140, 6)),
        ]),
        index=dates,
        columns=syms,
    )
    asof = dates[119]
    cfg = StockClusterConfig(lookback_days=120, n_clusters=3, winsorize_mad=4.0, use_ledoit_wolf=True)
    snap_base = DeterministicStockClusterer(cfg).fit_asof(df, asof)

    # Permute columns & dates, truncate/mutate future, rescale features
    snap_perm = DeterministicStockClusterer(cfg).fit_asof(
        df.loc[rng.permutation(dates), rng.permutation(syms).tolist()], asof
    )
    assert snap_perm.cluster_map == snap_base.cluster_map

    df_mut = df.copy()
    df_mut.loc[df_mut.index > asof] = 1e6
    snap_mut = DeterministicStockClusterer(cfg).fit_asof(df_mut, asof)
    assert snap_mut.cluster_map == snap_base.cluster_map

    snap_scaled = DeterministicStockClusterer(cfg).fit_asof(df * 1e4, asof)
    assert compute_adjusted_rand_index(snap_base.cluster_map, snap_scaled.cluster_map) == pytest.approx(1.0)

    # Single stock -> UNCLUSTERED_LABEL
    snap_1 = DeterministicStockClusterer(cfg).fit_asof(df[["S00"]], asof)
    assert snap_1.cluster_map == {"S00": UNCLUSTERED_LABEL}

    # Crowding causality under future mutation
    c_hist = pd.DataFrame({"f1": rng.normal(0, 1, 50)}, index=dates[:50])
    p_base = compute_causal_crowding_percentile(c_hist, dates[30])
    c_mut = c_hist.copy()
    c_mut.iloc[31:] = 999.0
    p_mut = compute_causal_crowding_percentile(c_mut, dates[30])
    np.testing.assert_allclose(p_base.to_numpy(), p_mut.to_numpy(), atol=1e-12)

    # project_capped_weights & shrunk_ir_weights factor permutation invariance
    raw_ir = pd.Series({"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.15, "e": 0.1, "f": 0.08})
    fmap = {"a": "f1", "b": "f1", "c": "f2", "d": "f2", "e": "f3", "f": "f3"}
    w_proj = project_capped_weights(raw_ir, fmap, factor_cap=0.25, family_cap=0.40)
    rev_ir = raw_ir.iloc[::-1]
    w_proj_rev = project_capped_weights(rev_ir, fmap, factor_cap=0.25, family_cap=0.40).reindex(w_proj.index)
    np.testing.assert_allclose(w_proj.to_numpy(), w_proj_rev.to_numpy(), atol=1e-12)

    ic_df = pd.DataFrame(rng.normal(0.03, 0.04, (30, 5)), index=dates[:30], columns=["a", "b", "c", "d", "e"])
    w_ir = shrunk_ir_weights(ic_df, max_weight=0.40, min_weight=0.05, lag=1)
    w_ir_perm = shrunk_ir_weights(
        ic_df.iloc[rng.permutation(30)][["e", "c", "a", "d", "b"]],
        max_weight=0.40,
        min_weight=0.05,
        lag=1,
    )[["a", "b", "c", "d", "e"]]
    np.testing.assert_allclose(w_ir.to_numpy(), w_ir_perm.to_numpy(), atol=1e-12)
