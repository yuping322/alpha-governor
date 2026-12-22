"""Unit, invariant, and bugfix regression tests for alpha_governor.clustering (v11.0)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor._numerics import is_constant_1d
from alpha_governor.clustering import (
    META_HIGH_VOL,
    META_LOW_VOL,
    UNCLUSTERED_LABEL,
    VALID_NEUTRALIZE_MODES,
    DeterministicStockClusterer,
    StockClusterConfig,
    WardClusterResidualizer,
    WardResidualizerConfig,
    apply_neutralization,
    blend_industry_and_cluster_neutralization,
    neutralize_by_group,
)
from alpha_governor.clustering.stock_cluster import _rank_zscore_series
from tests.fixtures.synthetic import make_synthetic_returns


def test_public_exports() -> None:
    assert VALID_NEUTRALIZE_MODES == ("none", "ward_cluster", "industry_cluster_blend")
    assert UNCLUSTERED_LABEL == "C_UNCLUSTERED"
    assert META_LOW_VOL == "LOW_VOL_CLUSTER"
    assert META_HIGH_VOL == "HIGH_VOL_CLUSTER"


def test_zero_rng_determinism_and_unsorted_index_safety() -> None:
    rets = make_synthetic_returns(n_days=140, n_groups=4, per_group=6)
    cfg = StockClusterConfig(lookback_days=120, n_clusters=4, linkage_method="ward")
    clusterer = DeterministicStockClusterer(cfg)
    asof = rets.index[-1]

    snap_1 = clusterer.fit_asof(rets, asof_date=asof)
    # Reverse date order: unsorted DatetimeIndex must produce identical clusters
    snap_unsorted = clusterer.fit_asof(rets.iloc[::-1], asof_date=asof)

    assert snap_1.cluster_map == snap_unsorted.cluster_map
    assert snap_1.meta_cluster_map == snap_unsorted.meta_cluster_map
    assert snap_1.cluster_vols == snap_unsorted.cluster_vols
    assert snap_1.n_clustered_stocks == 24
    assert snap_1.n_unclustered_stocks == 0


@pytest.mark.parametrize("linkage_method", ["ward", "average"])
def test_permutation_invariance(linkage_method: str) -> None:
    rets = make_synthetic_returns(n_days=140, n_groups=4, per_group=6)
    clusterer = DeterministicStockClusterer(
        StockClusterConfig(lookback_days=120, n_clusters=4, linkage_method=linkage_method)
    )
    asof = rets.index[-1]

    perm_cols = list(reversed(rets.columns.tolist()))
    snap_a = clusterer.fit_asof(rets, asof_date=asof)
    snap_b = clusterer.fit_asof(rets[perm_cols], asof_date=asof)

    assert snap_a.cluster_map == snap_b.cluster_map
    assert snap_a.meta_cluster_map == snap_b.meta_cluster_map
    assert snap_a.cluster_vols == snap_b.cluster_vols

    for g in range(4):
        labels = {snap_a.cluster_map[f"S{g:02d}_{j:02d}"] for j in range(6)}
        assert len(labels) == 1


def test_strict_pit_cutoff() -> None:
    rets = make_synthetic_returns(n_days=160, n_groups=4, per_group=6)
    asof_idx = 130
    asof = rets.index[asof_idx]

    corrupted = rets.copy()
    corrupted.iloc[asof_idx + 1 :] = 100.0

    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=100, n_clusters=4))
    snap_clean = clusterer.fit_asof(rets, asof_date=asof)
    snap_corrupt = clusterer.fit_asof(corrupted, asof_date=asof)
    assert snap_clean.cluster_map == snap_corrupt.cluster_map
    assert snap_clean.meta_cluster_map == snap_corrupt.meta_cluster_map
    assert snap_clean.cluster_vols == snap_corrupt.cluster_vols

    panel_dates = rets.index[[120, 130]]
    vals = np.sin(np.arange(len(panel_dates) * len(rets.columns), dtype=np.float64)).reshape(
        len(panel_dates), len(rets.columns)
    )
    factor_panel = pd.DataFrame(vals, index=panel_dates, columns=rets.columns)
    res = WardClusterResidualizer(WardResidualizerConfig(lookback_days=100, n_clusters=4, min_group_size=3))
    resid_clean, labels_clean = res.fit_transform_panel(factor_panel, rets)
    resid_corrupt, labels_corrupt = res.fit_transform_panel(factor_panel, corrupted)
    pd.testing.assert_frame_equal(resid_clean, resid_corrupt)
    pd.testing.assert_frame_equal(labels_clean, labels_corrupt)


def test_inf_poisoning_and_tiny_scale_invariance() -> None:
    rets = make_synthetic_returns(n_days=140, n_groups=4, per_group=6)
    rets_inf = rets.copy()
    rets_inf.iloc[10, 0] = np.inf
    rets_inf.iloc[20, 1] = -np.inf
    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=120, n_clusters=4))
    snap = clusterer.fit_asof(rets_inf, asof_date=rets_inf.index[-1])
    assert snap.n_clustered_stocks == 24
    assert all(np.isfinite(v) for v in snap.cluster_vols.values())

    # Tiny scale (1e-8) must still recover exact same clusters
    snap_orig = clusterer.fit_asof(rets, asof_date=rets.index[-1])
    snap_tiny = clusterer.fit_asof(rets * 1e-8, asof_date=rets.index[-1])
    assert snap_orig.cluster_map == snap_tiny.cluster_map

    # is_constant_1d & _rank_zscore_series scale invariance
    assert is_constant_1d(np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * 1e-13) is False
    assert is_constant_1d(1e10 + np.array([-2e-6, -1e-6, 0.0, 1e-6, 2e-6])) is True
    syms = [f"S{i}" for i in range(5)]
    z_small = _rank_zscore_series(pd.Series([1e-13, 2e-13, 3e-13, 4e-13, 5e-13], index=syms))
    assert np.isclose(float(z_small.std(ddof=0)), 1.0, atol=1e-9)


def test_residualizer_routes_unclustered_label_to_global_fallback() -> None:
    """Critical regression: UNCLUSTERED_LABEL must fall back to global mean, never form a fake cluster."""
    syms = [f"S{i:02d}" for i in range(10)]
    raw = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=syms)
    cmap = {s: ("C00" if i < 5 else UNCLUSTERED_LABEL) for i, s in enumerate(syms)}
    res = WardClusterResidualizer(WardResidualizerConfig(min_group_size=3, standardize_within_cluster=False))
    out = res.residualize_cross_section(raw, cmap)
    # C00 stocks demeaned within C00 => 0.0; UNCLUSTERED_LABEL stocks demeaned against global mean 5.0 => +5.0
    assert np.allclose(out.iloc[:5].to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(out.iloc[5:].to_numpy(), 5.0, atol=1e-12)


def test_apply_neutralization_all_modes() -> None:
    syms = [f"S{i:02d}" for i in range(16)]
    raw_frame = pd.DataFrame(
        {"F1": np.arange(16, dtype=np.float64), "F2": np.arange(16, 0, -1, dtype=np.float64) ** 2},
        index=syms,
    )
    cluster_map: dict[str, object] = {
        s: ("C00" if i < 6 else ("C01" if i < 12 else (None if i < 14 else "")))
        for i, s in enumerate(syms)
    }
    industry_map = {s: f"IND_{i % 2}" for i, s in enumerate(syms)}

    out_none = apply_neutralization(raw_frame, "none", cluster_map, industry_map)
    pd.testing.assert_frame_equal(out_none, raw_frame.astype(np.float64))

    out_ward = apply_neutralization(raw_frame, "ward_cluster", cluster_map, industry_map, min_group_size=3)
    sanitized_clu = {
        s: (UNCLUSTERED_LABEL if (v is None or str(v).strip() == "") else str(v))
        for s, v in cluster_map.items()
    }
    pd.testing.assert_frame_equal(out_ward, neutralize_by_group(raw_frame, sanitized_clu, min_group_size=3))

    out_blend = apply_neutralization(raw_frame, "industry_cluster_blend", cluster_map, industry_map)
    expected_blend = blend_industry_and_cluster_neutralization(
        raw_frame, industry_map=industry_map, cluster_map=sanitized_clu, cluster_blend=0.25, min_group_size=3
    )
    pd.testing.assert_frame_equal(out_blend, expected_blend)

    with pytest.raises(ValueError, match="Unsupported neutralize_mode"):
        apply_neutralization(raw_frame, "invalid_mode", cluster_map, industry_map)
