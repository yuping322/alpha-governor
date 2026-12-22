"""Tests for dual-cap basket construction, multi-horizon execution, overlay, and beta audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.audit import audit_portfolio_beta_exposure
from alpha_governor.clustering import UNCLUSTERED_LABEL
from alpha_governor.execution import (
    DualCapBasketConfig,
    ExecutionOverlay1d,
    build_dual_cap_buffered_basket,
    build_static_hybrid_executor,
    half_life_sell_buffer_pct,
)
from tests.fixtures.synthetic import make_cross_section_inputs


def test_dual_caps_industry_cluster_unclustered_and_single_weight() -> None:
    _, ind_map, clu_map, tradable, mv, scores = make_cross_section_inputs(
        n_stocks=60, n_industries=6, n_thematic_cluster=20, n_unclustered=6
    )
    cfg = DualCapBasketConfig(
        top_k=20,
        industry_cap=0.25,
        cluster_cap=0.35,
        unclustered_cap=0.10,
        max_single_weight=0.07,
        weighting_mode="sqrt_cap",
    )
    w = build_dual_cap_buffered_basket(
        scores=scores,
        prev_holdings={},
        industry_map=ind_map,
        cluster_map=clu_map,
        cfg=cfg,
        tradable_mask=tradable,
        total_mv_rmb=mv,
    )
    assert len(w) == 20
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(w.values()) <= 0.07 + 1e-6

    ind_w: dict[str, float] = {}
    clu_w: dict[str, float] = {}
    for sym, wt in w.items():
        ind_w[ind_map[sym]] = ind_w.get(ind_map[sym], 0.0) + wt
        clu_w[clu_map[sym]] = clu_w.get(clu_map[sym], 0.0) + wt
    assert max(ind_w.values()) <= 0.25 + 1e-6
    assert clu_w.get("C00", 0.0) <= 0.35 + 1e-6
    assert clu_w.get(UNCLUSTERED_LABEL, 0.0) <= 0.10 + 1e-6


def test_half_life_sell_buffer_and_turnover_cap() -> None:
    assert half_life_sell_buffer_pct(10.0) == 0.0
    assert half_life_sell_buffer_pct(20.0) == 0.25
    assert half_life_sell_buffer_pct(60.0) == 0.40

    syms = [f"S{i:02d}" for i in range(40)]
    ind_map = {s: f"IND_{i % 5}" for i, s in enumerate(syms)}
    scores = pd.Series(np.linspace(1.0, 0.0, 40), index=syms)

    # S12 is ranked 13th (outside top_k=10, inside top 40% = 16)
    prev = {"S12": 0.5, "S35": 0.5}
    w_buf = build_dual_cap_buffered_basket(
        scores, prev, ind_map, cfg=DualCapBasketConfig(top_k=10, sell_buffer_pct=0.40, industry_cap=0.40, max_single_weight=0.20)
    )
    assert "S12" in w_buf
    assert "S35" not in w_buf

    # Fast signal (buffer=0.0) drops S12 immediately
    w_nobuf = build_dual_cap_buffered_basket(
        scores, prev, ind_map, cfg=DualCapBasketConfig(top_k=10, sell_buffer_pct=0.0, industry_cap=0.40, max_single_weight=0.20)
    )
    assert "S12" not in w_nobuf


def test_multi_horizon_staggered_executor_and_hybrid_builder() -> None:
    syms = [f"S{i:02d}" for i in range(40)]
    ind_map = {s: f"IND_{i % 5}" for i, s in enumerate(syms)}
    clu_map = {s: f"C{i % 4:02d}" for i, s in enumerate(syms)}
    scores_a = pd.Series(np.linspace(1.0, 0.0, 40), index=syms)
    scores_d = pd.Series(np.linspace(0.0, 1.0, 40), index=syms)

    overlay = ExecutionOverlay1d(overlay_weight=0.15, veto_bottom_pct=0.10)
    ex = build_static_hybrid_executor(top_k=10, mode="balanced_50_50", max_single_weight=0.15, overlay=overlay)
    w0 = ex.step(0, {"alpha_satellite": scores_a, "defensive_core": scores_d}, ind_map, cluster_map=clu_map, short_pv_scores=scores_a)
    assert sum(w0.values()) == pytest.approx(1.0, abs=1e-9)

    w5 = ex.step(5, {"alpha_satellite": scores_a, "defensive_core": scores_d}, ind_map, cluster_map=clu_map, short_pv_scores=scores_a)
    assert sum(w5.values()) == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(ValueError, match="Unsupported hybrid mode"):
        build_static_hybrid_executor(top_k=10, mode="dynamic_vol_timing")


def test_portfolio_beta_audit() -> None:
    dates = pd.bdate_range("2025-01-02", periods=60)
    t = np.arange(60, dtype=np.float64)
    mkt = pd.Series(0.01 * np.sin(0.2 * t), index=dates)
    port = 1.0 * mkt + 0.002 * np.cos(0.35 * t)
    audit = audit_portfolio_beta_exposure(port, mkt)
    assert np.isfinite(audit.beta)
    assert audit.beta == pytest.approx(1.0, abs=0.15)
