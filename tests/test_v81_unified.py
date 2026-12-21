"""Tests for unified Alpha-Governor v8.1 main package."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import alpha_governor
from alpha_governor.allocator import (
    AsymmetricGovernorV8,
    V8ExecutionConfig,
    V8GovernorConfig,
    apply_bond_etf_overlay,
    apply_futures_hedge_overlay,
    build_buffered_weights_v8,
    build_static9_invvol_ir_weights,
    project_capped_weights,
    resolve_family_map,
)
from alpha_governor.evaluation import (
    AdmissionConfig,
    FactorState,
    LifecycleConfig,
    LifecycleManager,
    compute_correlation_penalty,
    compute_cross_sectional_corr,
    evaluate_factor_admission,
    gram_schmidt_orthogonalize,
    run_admission_batch,
)
from alpha_governor.factors import FactorRegistry


def test_version_and_no_random_kmeans_in_src() -> None:
    """Confirm version sync and that v7 random-seeded K-Means is absent from unified src/."""
    assert alpha_governor.__version__ == "10.0.0"
    pyproject_text = (pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{alpha_governor.__version__}"' in pyproject_text

    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "alpha_governor"
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "kmeans" not in text.lower(), f"Found legacy kmeans reference in {py_file}"
        if py_file.name != "synthetic_demo.py":
            assert "default_rng" not in text, f"Found RNG call in {py_file}"


def test_resolve_family_map_from_registry() -> None:
    reg = FactorRegistry()
    sf_ids = reg.get_super_factor_ids()
    meta = reg.get_group_metadata()
    fam_map = resolve_family_map(sf_ids, registry_metadata=meta)
    assert set(fam_map.keys()) == set(sf_ids)
    assert all(isinstance(v, str) and len(v) > 0 for v in fam_map.values())


def test_correlation_penalty_and_gram_schmidt() -> None:
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    assets = [f"A{i:02d}" for i in range(40)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])

    base = np.tile(np.linspace(-2.0, 2.0, 40), 10)
    ortho = np.tile(np.sin(np.linspace(0.0, 4.0 * np.pi, 40)), 10)
    df = pd.DataFrame(
        {
            "F_A": base,
            "F_A_DUP": base * 0.99 + ortho * 0.05,
            "F_ORTHO": ortho,
        },
        index=idx,
    )

    corr = compute_cross_sectional_corr(df)
    pen = compute_correlation_penalty(corr, threshold=0.35, max_penalty=0.75)
    assert pen["F_ORTHO"] > pen["F_A"]
    assert pen["F_ORTHO"] > pen["F_A_DUP"]
    assert pen["F_ORTHO"] > 0.90

    raw_ir = pd.Series({"F_A": 0.5, "F_A_DUP": 0.5, "F_ORTHO": 0.5})
    fam = {"F_A": "fam1", "F_A_DUP": "fam2", "F_ORTHO": "fam3"}
    w_pen = project_capped_weights(raw_ir, fam, factor_cap=0.60, family_cap=0.60, corr_penalty=pen)
    assert w_pen["F_ORTHO"] > w_pen["F_A"]
    assert w_pen.sum() == pytest.approx(1.0)

    gs = gram_schmidt_orthogonalize(df, ordered_cols=["F_A", "F_A_DUP", "F_ORTHO"])
    gs_corr = compute_cross_sectional_corr(gs)
    first_day = gs.xs(dates[0], level="date")
    assert abs(first_day["F_A"].corr(first_day["F_A_DUP"], method="pearson")) < 1e-10
    assert abs(gs_corr.loc["F_A", "F_A_DUP"]) < 0.10


def test_governor_pit_causality_isolation_and_post_ema_caps() -> None:
    fids = ["SF01", "SF02", "SF03", "SF04", "SF05", "SF06"]
    signal_days = list(range(0, 200, 5))
    vals = np.zeros((len(signal_days), len(fids)), dtype=np.float64)
    for i, s in enumerate(signal_days):
        for j in range(len(fids)):
            vals[i, j] = 0.02 + 0.005 * (j + 1) + 0.01 * np.sin(0.2 * i + j)
    long_df = pd.DataFrame(vals, index=signal_days, columns=fids)
    veto_df = long_df * 1.1

    cfg = V8GovernorConfig(horizon_days=20, rolling_window_days=100, factor_cap=0.25, family_cap=0.45)
    fam_overrides = {
        "SF01": "F1",
        "SF02": "F1",
        "SF03": "F2",
        "SF04": "F2",
        "SF05": "F3",
        "SF06": "F3",
    }
    lm1 = LifecycleManager(
        config=LifecycleConfig(min_active_periods=2, demote_icir_thresh=-0.05),
        initial_states={fid: FactorState.ACTIVE for fid in fids},
    )
    gov1 = AsymmetricGovernorV8(fids, config=cfg, family_overrides=fam_overrides, lifecycle_manager=lm1)

    t_eval = 150
    w1_l, w1_v = gov1.compute_causal_weights(t=t_eval, signal_days=signal_days, long_ex_df=long_df, veto_ex_df=veto_df)

    # Perturb future data strictly after cutoff (s > t - 21 = 129)
    long_perturbed = long_df.copy()
    veto_perturbed = veto_df.copy()
    future_mask = np.array(signal_days) > (t_eval - 21)
    long_perturbed.iloc[future_mask] = -999.0
    veto_perturbed.iloc[future_mask] = 999.0

    lm2 = LifecycleManager(
        config=LifecycleConfig(min_active_periods=2, demote_icir_thresh=-0.05),
        initial_states={fid: FactorState.ACTIVE for fid in fids},
    )
    gov2 = AsymmetricGovernorV8(fids, config=cfg, family_overrides=fam_overrides, lifecycle_manager=lm2)
    w2_l, w2_v = gov2.compute_causal_weights(
        t=t_eval, signal_days=signal_days, long_ex_df=long_perturbed, veto_ex_df=veto_perturbed
    )
    pd.testing.assert_series_equal(w1_l, w2_l)
    pd.testing.assert_series_equal(w1_v, w2_v)

    # Emergency data health isolation must immediately zero out SF01 AND preserve factor_cap & family_cap
    w3_l, w3_v = gov1.compute_causal_weights(
        t=t_eval + 5,
        signal_days=signal_days,
        long_ex_df=long_df,
        veto_ex_df=veto_df,
        data_health_ok={"SF01": False},
    )
    assert lm1.get_state("SF01") == FactorState.COOLDOWN
    assert w3_l["SF01"] == 0.0
    assert w3_v["SF01"] == 0.0
    assert w3_l.sum() == pytest.approx(1.0)
    assert float(w3_l.max()) <= cfg.factor_cap + 1e-9
    for fam_name in ("F1", "F2", "F3"):
        fam_sum = sum(float(w3_l[fid]) for fid, fm in fam_overrides.items() if fm == fam_name)
        assert fam_sum <= cfg.family_cap + 1e-9

    # Length mismatch must raise ValueError
    with pytest.raises(ValueError, match="Length mismatch"):
        gov1.compute_causal_weights(t=t_eval, signal_days=signal_days[:-1], long_ex_df=long_df, veto_ex_df=veto_df)


def test_dual_track_execution_overlay_never_force_sells_holdings() -> None:
    syms = [f"S{i:02d}" for i in range(20)]
    base_scores = pd.Series(np.linspace(10.0, 1.0, 20), index=syms)
    short_pv = pd.Series(np.linspace(0.5, 1.0, 20), index=syms)
    short_pv["S00"] = -10.0  # already held -> must NOT be vetoed or sold
    short_pv["S01"] = -9.0   # new candidate -> MUST be vetoed

    prev_w = {"S00": 0.50, "S02": 0.50}
    ind_map = {s: f"I{i % 5}" for i, s in enumerate(syms)}
    tradable = pd.Series(True, index=syms)
    mvs = pd.Series(np.linspace(1e9, 2e10, 20), index=syms)

    cfg = V8ExecutionConfig(
        n_hold=5,
        hold_buffer=10,
        industry_cap=0.40,
        max_monthly_turnover=None,
        weighting_mode="sqrt_cap",
        max_single_weight=0.30,
        overlay_weight=0.15,
        overlay_veto_bottom_pct=0.15,
    )
    new_w = build_buffered_weights_v8(
        prev_weights=prev_w,
        base_scores=base_scores,
        industry_map=ind_map,
        tradable_mask=tradable,
        short_pv_scores=short_pv,
        total_mv_rmb=mvs,
        cfg=cfg,
    )
    assert "S00" in new_w
    assert "S01" not in new_w
    assert sum(new_w.values()) == pytest.approx(1.0)
    assert max(new_w.values()) <= 0.30 + 1e-9


def test_admission_pipeline_accepts_good_rejects_noise_and_redundant() -> None:
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    assets = [f"STK{i:02d}" for i in range(30)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])

    t_grid = np.arange(60)[:, None]
    a_grid = np.arange(30)[None, :]
    good_mat = np.sin(0.08 * t_grid + 0.35 * a_grid)
    bad_noise = np.sin(1.9 * t_grid * (a_grid + 1.0))  # includes constant t=0 row -> verifies zero warnings
    dup_mat = good_mat * 0.99 + 0.01 * np.cos(0.1 * a_grid)
    fwd_ret = 0.012 * good_mat + 0.002 * np.cos(0.2 * t_grid + 0.5 * a_grid)

    good_s = pd.Series(good_mat.ravel(), index=idx, name="F_GOOD")
    noise_s = pd.Series(bad_noise.ravel(), index=idx, name="F_NOISE")
    dup_s = pd.Series(dup_mat.ravel(), index=idx, name="F_DUP")
    fwd_s = pd.Series(fwd_ret.ravel(), index=idx, name="fwd_ret")

    active_panel = pd.DataFrame({"F_ACTIVE_BASE": good_mat.ravel()}, index=idx)
    cfg = AdmissionConfig(min_dates=40, min_abs_ic=0.05, min_icir=0.3, min_half_life_days=3.0, max_abs_corr=0.65)

    res_good = evaluate_factor_admission(good_s, fwd_s, config=cfg)
    assert res_good.passed, f"Expected F_GOOD to pass, got {res_good.reject_reasons}"
    assert res_good.placebo_p_value <= 0.05

    res_noise = evaluate_factor_admission(noise_s, fwd_s, config=cfg)
    assert not res_noise.passed

    res_dup = evaluate_factor_admission(dup_s, fwd_s, active_panel=active_panel, config=cfg)
    assert not res_dup.passed
    assert "orthogonality" in res_dup.reject_reasons

    batch = run_admission_batch(pd.DataFrame({"F_GOOD": good_s, "F_NOISE": noise_s}), fwd_s, config=cfg)
    assert list(batch["factor_id"]) == ["F_GOOD", "F_NOISE"]


def test_static9_and_overlays() -> None:
    w = build_static9_invvol_ir_weights({"A": 0.4, "B": 0.2, "C": 0.1}, {"A": 0.2, "B": 0.2, "C": 0.1}, max_single_weight=0.5)
    assert sum(w.values()) == pytest.approx(1.0)
    assert max(w.values()) <= 0.5 + 1e-9

    eq = np.array([0.01, -0.02, 0.015])
    idx = np.array([0.005, -0.015, 0.01])
    bond = np.array([0.001, 0.002, 0.0005])
    hedged = apply_futures_hedge_overlay(eq, idx, hedge_ratio=0.2, annual_basis_drag=0.03)
    blended = apply_bond_etf_overlay(eq, bond, equity_weight=0.8)
    assert hedged.shape == eq.shape
    assert blended.shape == eq.shape
