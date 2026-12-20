"""Red-team and unit tests for Alpha-Governor v9 deterministic stock clustering & crowding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.allocator.v9_cluster_governor import (
    ClusterAwareGovernorV9,
    V9ExecutionConfig,
    V9GovernorConfig,
    build_buffered_weights_v9,
)
from alpha_governor.clustering.stock_cluster import (
    META_HIGH_VOL,
    META_LOW_VOL,
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
    blend_industry_and_cluster_neutralization,
    neutralize_by_group,
)
from alpha_governor.evaluation.crowding import (
    CrowdingConfig,
    apply_crowding_discount,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)


def _make_synthetic_returns(n_days: int = 160, n_groups: int = 4, per_group: int = 10) -> pd.DataFrame:
    """Create deterministic latent-cluster stock returns with a shared market factor."""
    rng = np.random.default_rng(12345)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    mkt = rng.normal(0.0, 0.012, size=n_days)

    cols: dict[str, np.ndarray] = {}
    for g in range(n_groups):
        # Distinct volatility tiers so meta-clusters separate cleanly
        vol_scale = 0.008 + 0.006 * g
        latent = rng.normal(0.0, vol_scale, size=n_days)
        for j in range(per_group):
            sym = f"S{g:02d}_{j:02d}"
            beta = 0.8 + 0.04 * j
            idio = rng.normal(0.0, 0.003, size=n_days)
            cols[sym] = beta * mkt + 0.85 * latent + idio

    return pd.DataFrame(cols, index=dates, dtype=np.float64)


def test_stock_clustering_zero_seed_permutation_invariance() -> None:
    """Shuffling input column order must yield bit-identical cluster & meta-cluster maps."""
    rets = _make_synthetic_returns(n_days=140, n_groups=4, per_group=8)
    cfg = StockClusterConfig(lookback_days=120, n_clusters=4, linkage_method="average")
    clusterer = DeterministicStockClusterer(cfg)
    asof = rets.index[-1]

    snap_a = clusterer.fit_asof(rets, asof_date=asof)

    shuffled_cols = list(reversed(rets.columns.tolist()))
    snap_b = clusterer.fit_asof(rets[shuffled_cols], asof_date=asof)

    assert snap_a.cluster_map == snap_b.cluster_map
    assert snap_a.meta_cluster_map == snap_b.meta_cluster_map
    assert snap_a.cluster_vols == snap_b.cluster_vols
    assert snap_a.n_clustered_stocks == 32
    assert snap_a.n_unclustered_stocks == 0

    # Verify each synthetic latent group was cleanly recovered as a single cluster
    for g in range(4):
        labels = {snap_a.cluster_map[f"S{g:02d}_{j:02d}"] for j in range(8)}
        assert len(labels) == 1


def test_stock_clustering_strict_pit_no_future_leakage() -> None:
    """Mutating returns after asof_date must not alter cluster assignments."""
    rets = _make_synthetic_returns(n_days=160, n_groups=4, per_group=6)
    asof = rets.index[130]
    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=100, n_clusters=4))

    snap_clean = clusterer.fit_asof(rets, asof_date=asof)

    corrupted = rets.copy()
    corrupted.iloc[131:] = 99.0  # Massive future shock
    snap_corrupted = clusterer.fit_asof(corrupted, asof_date=asof)

    assert snap_clean.cluster_map == snap_corrupted.cluster_map
    assert snap_clean.meta_cluster_map == snap_corrupted.meta_cluster_map
    assert snap_clean.cluster_vols == snap_corrupted.cluster_vols


def test_unclustered_low_coverage_and_neutralize_fallback() -> None:
    """Low-coverage or constant-return stocks route to C_UNCLUSTERED and fall back cleanly."""
    rets = _make_synthetic_returns(n_days=120, n_groups=3, per_group=6)
    rets["NEW_IPO"] = np.nan
    rets.iloc[-10:, rets.columns.get_loc("NEW_IPO")] = 0.01
    rets["SUSPENDED"] = 0.0

    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=100, n_clusters=3))
    snap = clusterer.fit_asof(rets, asof_date=rets.index[-1])

    assert snap.cluster_map["NEW_IPO"] == UNCLUSTERED_LABEL
    assert snap.cluster_map["SUSPENDED"] == UNCLUSTERED_LABEL
    assert snap.meta_cluster_map["NEW_IPO"] == UNCLUSTERED_LABEL
    assert snap.n_unclustered_stocks == 2

    factor_df = pd.DataFrame(
        {"F1": np.arange(len(rets.columns), dtype=float), "F2": np.arange(len(rets.columns), 0, -1, dtype=float)},
        index=rets.columns,
    )
    ind_map = {s: f"IND_{i % 3}" for i, s in enumerate(rets.columns)}
    blended = blend_industry_and_cluster_neutralization(
        factor_df, industry_map=ind_map, cluster_map=snap.cluster_map, cluster_blend=0.5
    )
    assert blended.shape == factor_df.shape
    assert np.isfinite(blended.to_numpy()).all()

    clu_only = neutralize_by_group(factor_df, snap.cluster_map, min_group_size=3)
    assert np.isfinite(clu_only.loc["NEW_IPO"].to_numpy()).all()


def test_crowding_causal_percentile_and_smooth_discount() -> None:
    """Crowding percentile must ignore future rows and apply smooth bounded discounts."""
    dates = pd.bdate_range("2025-01-02", periods=40)
    raw_hist = pd.DataFrame(
        {
            "F_HOT": np.linspace(0.0, 1.0, 40),
            "F_COOL": np.linspace(1.0, 0.0, 40),
        },
        index=dates,
    )
    asof = dates[29]
    cfg = CrowdingConfig(history_window=30, min_history=20)
    pct_clean = compute_causal_crowding_percentile(raw_hist, asof_date=asof, cfg=cfg)

    corrupted = raw_hist.copy()
    corrupted.iloc[30:] = -999.0
    pct_corrupted = compute_causal_crowding_percentile(corrupted, asof_date=asof, cfg=cfg)

    pd.testing.assert_series_equal(pct_clean, pct_corrupted)
    assert pct_clean["F_HOT"] == pytest.approx(1.0)
    assert pct_clean["F_COOL"] < 0.1

    base_w = pd.Series({"F_HOT": 0.50, "F_COOL": 0.50})
    disc_w = apply_crowding_discount(base_w, pct_clean, discount_start_pct=0.80, max_discount=0.35)
    assert disc_w.sum() == pytest.approx(1.0)
    assert disc_w["F_HOT"] < base_w["F_HOT"]
    assert disc_w["F_HOT"] > 0.0  # Never zeroed out
    assert disc_w["F_COOL"] > base_w["F_COOL"]


def test_cross_sectional_crowding_raw_graceful_missing() -> None:
    """Raw crowding score works even when valuation_series is omitted."""
    syms = [f"A{i:02d}" for i in range(20)]
    fdf = pd.DataFrame({"F1": np.arange(20, dtype=float), "F2": np.arange(20, 0, -1, dtype=float)}, index=syms)
    to = pd.Series(np.linspace(1.0, 5.0, 20), index=syms)
    cmap = {s: ("C00" if i >= 15 else f"C{i % 4:02d}") for i, s in enumerate(syms)}

    raw = compute_cross_sectional_crowding_raw(fdf, turnover_series=to, valuation_series=None, cluster_map=cmap)
    assert np.isfinite(raw["F1"]) and np.isfinite(raw["F2"])
    # F1 picks high-turnover, single-cluster stocks -> strictly higher crowding than F2
    assert raw["F1"] > raw["F2"]


def test_dual_cap_executor_blocks_cross_industry_thematic_crowding() -> None:
    """Cluster cap must stop cross-industry thematic concentration & hold on final weights."""
    # 20 top-ranked stocks span 5 industries (4 each) so industry_cap=0.20 alone wouldn't stop them,
    # BUT all 20 belong to the SAME dynamic cluster C00!
    syms = [f"STK{i:02d}" for i in range(60)]
    scores = pd.Series(np.linspace(1.0, 0.01, 60), index=syms)
    ind_map = {s: f"IND_{i % 6}" for i, s in enumerate(syms)}
    clu_map = {
        s: ("C00" if i < 20 else f"C{1 + (i % 5):02d}")
        for i, s in enumerate(syms)
    }
    tradable = pd.Series(True, index=syms)
    # Skewed market caps so mega-caps sit in C00
    mv = pd.Series([1e12 if i < 20 else 2e10 for i in range(60)], index=syms)

    cfg = V9ExecutionConfig(
        n_hold=20,
        hold_buffer=40,
        industry_cap=0.25,
        cluster_cap=0.25,
        unclustered_cap=0.10,
        max_single_weight=0.08,
        weighting_mode="sqrt_cap",
        enforce_weight_caps=True,
    )
    weights = build_buffered_weights_v9(
        prev_weights={},
        base_scores=scores,
        industry_map=ind_map,
        cluster_map=clu_map,
        tradable_mask=tradable,
        total_mv_rmb=mv,
        cfg=cfg,
    )

    assert len(weights) == 20
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert max(weights.values()) <= cfg.max_single_weight + 1e-6

    # Check both count and weight caps on C00
    c00_count = sum(1 for s in weights if clu_map[s] == "C00")
    c00_weight = sum(w for s, w in weights.items() if clu_map[s] == "C00")
    assert c00_count <= 5  # floor(20 * 0.25) = 5
    assert c00_weight <= cfg.cluster_cap + 1e-5

    # Check industry weight caps
    for ind in set(ind_map.values()):
        ind_w = sum(w for s, w in weights.items() if ind_map[s] == ind)
        assert ind_w <= cfg.industry_cap + 1e-5


def test_cluster_aware_governor_v9_end_to_end_with_meta_clusters() -> None:
    """ClusterAwareGovernorV9 runs causal global + meta-cluster weights and scoring cleanly."""
    factors = ["F0", "F1", "F2", "F3", "F4", "F5"]
    fam_overrides = {"F0": "VAL", "F1": "VAL", "F2": "QUAL", "F3": "QUAL", "F4": "PV", "F5": "PV"}
    signal_days = list(range(0, 600, 20))
    rng = np.random.default_rng(7)
    n_sig = len(signal_days)

    long_ex = pd.DataFrame(rng.normal(0.01, 0.03, size=(n_sig, 6)), columns=factors)
    veto_ex = pd.DataFrame(rng.normal(0.01, 0.03, size=(n_sig, 6)), columns=factors)
    meta_long = {
        META_LOW_VOL: pd.DataFrame(rng.normal(0.015, 0.025, size=(n_sig, 6)), columns=factors),
        META_HIGH_VOL: pd.DataFrame(rng.normal(0.005, 0.035, size=(n_sig, 6)), columns=factors),
    }
    meta_veto = {
        META_LOW_VOL: veto_ex.copy(),
        META_HIGH_VOL: veto_ex.copy(),
    }

    cfg = V9GovernorConfig(
        cluster_blend=0.5,
        use_crowding_discount=True,
        use_meta_cluster_weights=True,
        meta_local_blend=0.30,
        factor_cap=0.30,
        family_cap=0.50,
    )
    gov = ClusterAwareGovernorV9(factor_ids=factors, config=cfg, family_overrides=fam_overrides)
    crowding = pd.Series({"F0": 0.95, "F1": 0.40, "F2": 0.50, "F3": 0.50, "F4": 0.85, "F5": 0.30})

    wl, wv, meta_w = gov.compute_causal_weights(
        t=500,
        signal_days=signal_days,
        long_ex_df=long_ex,
        veto_ex_df=veto_ex,
        crowding_pct=crowding,
        meta_long_ex_dfs=meta_long,
        meta_veto_ex_dfs=meta_veto,
    )
    assert wl.sum() == pytest.approx(1.0, abs=1e-6)
    assert wv.sum() == pytest.approx(1.0, abs=1e-6)
    assert META_LOW_VOL in meta_w and META_HIGH_VOL in meta_w

    syms = [f"X{i:02d}" for i in range(40)]
    factor_frame = pd.DataFrame(rng.normal(0.0, 1.0, size=(40, 6)), index=syms, columns=factors)
    ind_map = {s: f"IND_{i % 4}" for i, s in enumerate(syms)}
    clu_map = {s: f"C{i % 4:02d}" for i, s in enumerate(syms)}
    meta_map = {s: (META_LOW_VOL if i % 2 == 0 else META_HIGH_VOL) for i, s in enumerate(syms)}

    scores = gov.score_cross_section_v9(
        factor_frame=factor_frame,
        industry_map=ind_map,
        cluster_map=clu_map,
        w_long=wl,
        w_veto=wv,
        meta_cluster_map=meta_map,
        meta_weights=meta_w,
    )
    assert len(scores) > 0
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_compute_aligned_factor_excess_deterministic_and_aligned():
    from alpha_governor.allocator.v9_cluster_governor import (
        compute_aligned_factor_excess,
    )

    rng = np.random.default_rng(7)
    syms = [f"S{i:03d}" for i in range(60)]
    ind_map = {s: f"IND_{i % 6}" for i, s in enumerate(syms)}
    clu_map = {s: i % 4 for i, s in enumerate(syms)}
    ff = pd.DataFrame({"f_good": rng.normal(size=60), "f_noise": rng.normal(size=60)}, index=syms)
    # Forward returns strictly correlate with f_good within each industry/cluster
    fwd = pd.Series(0.02 * ff["f_good"] + rng.normal(scale=0.005, size=60), index=syms)
    mv = pd.Series(np.linspace(1e9, 1e11, 60), index=syms)

    l1, v1 = compute_aligned_factor_excess(ff, fwd, ind_map, clu_map, cluster_blend=0.25, total_mv_rmb=mv)
    l2, v2 = compute_aligned_factor_excess(ff, fwd, ind_map, clu_map, cluster_blend=0.25, total_mv_rmb=mv)
    assert l1 == l2 and v1 == v2
    assert l1["f_good"] > 0.01
    assert v1["f_good"] > 0.01
