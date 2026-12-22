"""Regression tests for all 10 red-team findings in Alpha-Governor v11.0.0."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.clustering import _sanitize_group_map, apply_neutralization
from alpha_governor.clustering.stock_cluster import UNCLUSTERED_LABEL, neutralize_by_group
from alpha_governor.contracts import FactorMeta
from alpha_governor.execution.dual_cap_basket import (
    DualCapBasketConfig,
    build_dual_cap_buffered_basket,
    project_dual_group_weight_caps,
)
from alpha_governor.contracts import ContinuousAvoidGateRule
from alpha_governor.governance.governor import UnifiedAlphaGovernor, UnifiedGovernorConfig


def test_factor_meta_rejects_bare_string_allowed_pools() -> None:
    with pytest.raises(TypeError, match="allowed_pools"):
        FactorMeta(
            factor_id="f1",
            family="momentum",
            allowed_pools="ZZ800",  # type: ignore[arg-type]
        )


def test_score_cross_section_respects_negative_direction() -> None:
    meta = [
        FactorMeta(
            factor_id="neg_fac",
            family="rev",
            base_weight=1.0,
            direction=-1,
        )
    ]
    gov = UnifiedAlphaGovernor(meta, UnifiedGovernorConfig(neutralize_mode="none"))
    scores, weights, _ = gov.score_cross_section(
        {"neg_fac": pd.Series({"A": 10.0, "B": 5.0, "C": 1.0})},
    )
    assert weights == {"neg_fac": 1.0}
    assert scores["C"] > scores["B"] > scores["A"]


def test_score_cross_section_causal_mode_requires_explicit_weights() -> None:
    meta = [FactorMeta(factor_id="f1", family="mom", base_weight=1.0)]
    gov = UnifiedAlphaGovernor(
        meta,
        UnifiedGovernorConfig(weight_mode="causal_shrunk_ir", neutralize_mode="none"),
    )
    with pytest.raises(ValueError, match="causal_shrunk_ir"):
        gov.score_cross_section({"f1": pd.Series({"A": 1.0, "B": 2.0})})


def test_score_cross_section_rejects_duplicate_symbol_labels() -> None:
    meta = [FactorMeta(factor_id="f1", family="mom", base_weight=1.0)]
    gov = UnifiedAlphaGovernor(meta, UnifiedGovernorConfig(neutralize_mode="none"))
    dup = pd.Series([1.0, 2.0], index=["A", "A"])
    with pytest.raises(ValueError, match="duplicate symbol labels"):
        gov.score_cross_section({"f1": dup})


def test_continuous_avoid_gate_ignores_non_finite_values() -> None:
    cfg = UnifiedGovernorConfig(
        continuous_avoid_gates=(
            ContinuousAvoidGateRule(factor_id="risk", drop_pct=0.2, drop_high_tail=True),
        ),
        max_total_exclusion_pct=0.5,
    )
    gov = UnifiedAlphaGovernor([FactorMeta(factor_id="f1", family="mom", base_weight=1.0)], cfg)
    s = pd.Series(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.inf, -np.inf],
        index=[f"S{i}" for i in range(8)],
    )
    mask = gov.build_stage1_exclusion_mask(s.index, {"risk": s})
    assert not bool(mask["S6"])
    assert not bool(mask["S7"])


def test_clustering_maps_nan_to_unclustered() -> None:
    cleaned = _sanitize_group_map({"A": float("nan"), "B": None, "C": "  ", "D": "C1"})
    assert cleaned == {
        "A": UNCLUSTERED_LABEL,
        "B": UNCLUSTERED_LABEL,
        "C": UNCLUSTERED_LABEL,
        "D": "C1",
    }
    df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=["A", "B", "C", "D", "E"])
    g_nan = {"A": float("nan"), "B": float("nan"), "C": float("nan"), "D": "C1", "E": "C1"}
    g_unc = {"A": UNCLUSTERED_LABEL, "B": UNCLUSTERED_LABEL, "C": UNCLUSTERED_LABEL, "D": "C1", "E": "C1"}
    pd.testing.assert_frame_equal(
        neutralize_by_group(df, g_nan, min_group_size=3),
        neutralize_by_group(df, g_unc, min_group_size=3),
    )
    pd.testing.assert_frame_equal(
        apply_neutralization(df, "ward_cluster", cluster_map=g_nan, min_group_size=3),
        apply_neutralization(df, "ward_cluster", cluster_map=g_unc, min_group_size=3),
    )


def test_dual_cap_basket_none_and_nan_cluster_use_unclustered_cap() -> None:
    syms = [f"S{i:02d}" for i in range(10)]
    scores = pd.Series(np.linspace(10.0, 1.0, 10), index=syms)
    ind_map = {s: f"IND_{i % 5}" for i, s in enumerate(syms)}
    clu_map = {s: (None if i < 2 else (float("nan") if i < 4 else f"C{i % 3}")) for i, s in enumerate(syms)}
    cfg = DualCapBasketConfig(top_k=10, industry_cap=0.50, cluster_cap=0.50, unclustered_cap=0.10, max_single_weight=0.20)
    w = build_dual_cap_buffered_basket(
        scores=scores,
        prev_holdings={},
        industry_map=ind_map,
        cluster_map=clu_map,
        cfg=cfg,
    )
    unc_w = sum(w.get(s, 0.0) for s in syms[:4])
    assert unc_w <= 0.10 + 1e-6

    w_proj = project_dual_group_weight_caps(
        selected=syms,
        raw_w=np.ones(10) / 10.0,
        max_single_weight=0.20,
        industry_map=ind_map,
        cluster_map=clu_map,
        industry_cap=0.50,
        cluster_cap=0.50,
        unclustered_cap=0.10,
    )
    assert float(w_proj[:4].sum()) <= 0.10 + 1e-6


def test_dual_cap_basket_empty_scores_only_keeps_forced_positions() -> None:
    current = {"S00": 0.5, "S01": 0.5}
    tradable = pd.Series({"S00": True, "S01": True})
    w_all_tradable = build_dual_cap_buffered_basket(
        scores=pd.Series(dtype=np.float64),
        industry_map={"S00": "IND0", "S01": "IND1"},
        prev_holdings=current,
        tradable_mask=tradable,
        cfg=DualCapBasketConfig(top_k=5),
    )
    assert w_all_tradable == {}

    tradable_one_susp = pd.Series({"S00": False, "S01": True})
    w_one_forced = build_dual_cap_buffered_basket(
        scores=pd.Series({"S00": np.nan, "S01": np.nan}),
        industry_map={"S00": "IND0", "S01": "IND1"},
        prev_holdings=current,
        tradable_mask=tradable_one_susp,
        cfg=DualCapBasketConfig(top_k=5),
    )
    assert w_one_forced == {"S00": 0.5}


def test_dual_cap_basket_turnover_retention_respects_industry_cap() -> None:
    syms = [f"S{i:02d}" for i in range(20)]
    scores = pd.Series(np.linspace(20.0, 1.0, 20), index=syms)
    # First 8 held stocks all belong to IND_0; remaining 12 spread across IND_1..IND_4
    ind_map = {s: ("IND_0" if i < 8 else f"IND_{1 + (i - 8) % 4}") for i, s in enumerate(syms)}
    current = {f"S{i:02d}": 1.0 / 8.0 for i in range(8)}
    cfg = DualCapBasketConfig(
        top_k=10,
        industry_cap=0.20,
        sell_buffer_pct=0.0,
        max_rebalance_turnover=0.20,
    )
    w = build_dual_cap_buffered_basket(
        scores=scores,
        industry_map=ind_map,
        prev_holdings=current,
        cfg=cfg,
    )
    ind0_w = sum(val for sym, val in w.items() if ind_map[sym] == "IND_0")
    assert ind0_w <= 0.20 + 1e-6
