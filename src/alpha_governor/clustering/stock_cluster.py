"""Zero-random-seed rolling stock-space hierarchical clustering and neutralization.

Implements strictly causal, permutation-invariant stock clustering on trailing
market-residualized returns so Alpha-Governor v9 can detect cross-industry
crowding/thematic co-movement without stochastic K-Means fragility.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .._numerics import is_constant_1d

UNCLUSTERED_LABEL = "C_UNCLUSTERED"
META_LOW_VOL = "LOW_VOL_CLUSTER"
META_HIGH_VOL = "HIGH_VOL_CLUSTER"


@dataclass(frozen=True)
class StockClusterConfig:
    """Configuration for zero-random-seed rolling stock clustering."""

    lookback_days: int = 120
    min_coverage_ratio: float = 0.80
    n_clusters: int = 8
    shrinkage_lambda: float = 0.20
    linkage_method: Literal["average", "ward"] = "ward"
    remove_market_beta: bool = True
    vol_window_days: int = 60
    min_cluster_size_for_neutralize: int = 3


@dataclass(frozen=True)
class StockClusterSnapshot:
    """Point-in-time stock cluster assignment snapshot."""

    asof_date: pd.Timestamp
    cluster_map: dict[str, str]
    meta_cluster_map: dict[str, str]
    cluster_vols: dict[str, float]
    n_clustered_stocks: int
    n_unclustered_stocks: int


def _canonicalize_cluster_labels(
    symbols: Sequence[str],
    raw_labels: np.ndarray,
) -> dict[str, str]:
    """Map arbitrary linkage cluster IDs to canonical C00..C{K-1} deterministically.

    Sorting groups by (first lexicographical member symbol, group size) guarantees
    100% permutation invariance regardless of input column order.
    """
    groups: dict[int, list[str]] = {}
    for sym, lbl in zip(symbols, raw_labels):
        groups.setdefault(int(lbl), []).append(str(sym))

    ordered_groups = sorted(
        (sorted(members) for members in groups.values()),
        key=lambda members: (members[0], len(members)),
    )

    canonical: dict[str, str] = {}
    for idx, members in enumerate(ordered_groups):
        label = f"C{idx:02d}"
        for sym in members:
            canonical[sym] = label
    return canonical


class DeterministicStockClusterer:
    """Strict-PIT, zero-random-seed hierarchical stock clusterer."""

    def __init__(self, config: StockClusterConfig | None = None) -> None:
        self.cfg: StockClusterConfig = config or StockClusterConfig()
        if self.cfg.lookback_days < 20:
            raise ValueError(f"lookback_days must be >= 20, got {self.cfg.lookback_days}")
        if not (0.0 < self.cfg.min_coverage_ratio <= 1.0):
            raise ValueError(f"min_coverage_ratio must be in (0, 1], got {self.cfg.min_coverage_ratio}")
        if self.cfg.n_clusters < 2:
            raise ValueError(f"n_clusters must be >= 2, got {self.cfg.n_clusters}")
        if not (0.0 <= self.cfg.shrinkage_lambda <= 1.0):
            raise ValueError(f"shrinkage_lambda must be in [0, 1], got {self.cfg.shrinkage_lambda}")

    def fit_asof(
        self,
        returns_wide: pd.DataFrame,
        asof_date: Any,
        eligible_symbols: Sequence[str] | None = None,
        market_returns: pd.Series | None = None,
    ) -> StockClusterSnapshot:
        """Fit stock clusters using strictly causal data ``date <= asof_date``.

        Parameters
        ----------
        returns_wide : pd.DataFrame
            Daily stock returns indexed by DatetimeIndex, columns = symbol strings.
        asof_date : Any
            Point-in-time cutoff date (inclusive). Any rows after ``asof_date`` are
            strictly excluded.
        eligible_symbols : Sequence[str], optional
            Universe symbols to classify. Defaults to all columns of ``returns_wide``.
        market_returns : pd.Series, optional
            Benchmark daily return series for market-beta residualization. When omitted,
            uses the cross-sectional equal-weighted mean of eligible stocks.
        """
        ts = pd.Timestamp(asof_date)
        if returns_wide.empty:
            all_syms = sorted({str(s) for s in (eligible_symbols or [])})
            return StockClusterSnapshot(
                asof_date=ts,
                cluster_map={s: UNCLUSTERED_LABEL for s in all_syms},
                meta_cluster_map={s: UNCLUSTERED_LABEL for s in all_syms},
                cluster_vols={},
                n_clustered_stocks=0,
                n_unclustered_stocks=len(all_syms),
            )

        idx = pd.to_datetime(returns_wide.index)
        causal_df = returns_wide.loc[idx <= ts]
        if causal_df.empty:
            all_syms = sorted({str(s) for s in (eligible_symbols or returns_wide.columns)})
            return StockClusterSnapshot(
                asof_date=ts,
                cluster_map={s: UNCLUSTERED_LABEL for s in all_syms},
                meta_cluster_map={s: UNCLUSTERED_LABEL for s in all_syms},
                cluster_vols={},
                n_clustered_stocks=0,
                n_unclustered_stocks=len(all_syms),
            )

        window_df = causal_df.iloc[-self.cfg.lookback_days :].copy()
        window_df.columns = window_df.columns.astype(str)

        target_syms = (
            sorted({str(s) for s in eligible_symbols})
            if eligible_symbols is not None
            else sorted(window_df.columns.unique().tolist())
        )
        present_syms = [s for s in target_syms if s in window_df.columns]
        missing_syms = [s for s in target_syms if s not in window_df.columns]

        n_days = len(window_df)
        min_obs = max(10, int(np.ceil(n_days * self.cfg.min_coverage_ratio)))

        sub = window_df[present_syms].astype(np.float64)
        finite_sub = sub.where(np.isfinite(sub))
        valid_counts = finite_sub.notna().sum(axis=0)

        clustered_syms = sorted(
            s
            for s in present_syms
            if (
                valid_counts[s] >= min_obs
                and not is_constant_1d(finite_sub[s].to_numpy(dtype=np.float64))
            )
        )
        unclustered_syms = sorted(set(missing_syms) | (set(present_syms) - set(clustered_syms)))

        if len(clustered_syms) < 2:
            cluster_map = {s: UNCLUSTERED_LABEL for s in target_syms}
            return StockClusterSnapshot(
                asof_date=ts,
                cluster_map=cluster_map,
                meta_cluster_map=dict(cluster_map),
                cluster_vols={},
                n_clustered_stocks=0,
                n_unclustered_stocks=len(target_syms),
            )

        mat = sub[clustered_syms].to_numpy(dtype=np.float64, copy=True)

        # Residualize against market return to isolate thematic/style co-movement
        if self.cfg.remove_market_beta:
            if market_returns is not None and not market_returns.empty:
                mkt_series = market_returns.reindex(window_df.index).astype(np.float64)
                mkt = mkt_series.to_numpy(dtype=np.float64)
                if np.isfinite(mkt).sum() < min_obs:
                    mkt = np.nanmean(mat, axis=1)
            else:
                mkt = np.nanmean(mat, axis=1)

            mkt_finite = np.isfinite(mkt)
            if mkt_finite.sum() >= 10:
                mkt_centered = np.where(mkt_finite, mkt - np.nanmean(mkt[mkt_finite]), 0.0)
                mkt_var = float(np.sum(mkt_centered ** 2))
                if mkt_var > 1e-12:
                    col_means = np.nanmean(mat, axis=0)
                    centered = np.where(np.isfinite(mat), mat - col_means, 0.0)
                    betas = (mkt_centered @ centered) / mkt_var
                    mat = np.where(
                        np.isfinite(mat),
                        mat - np.outer(mkt_centered, betas),
                        np.nan,
                    )

        # Demean and fill residual NaNs with 0.0 for correlation computation
        col_means = np.nanmean(mat, axis=0)
        centered = np.where(np.isfinite(mat), mat - col_means, 0.0)
        norms = np.linalg.norm(centered, axis=0)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        normed = centered / safe_norms

        corr = normed.T @ normed
        corr = 0.5 * (corr + corr.T)
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)

        lam = self.cfg.shrinkage_lambda
        corr_shrunk = (1.0 - lam) * corr + lam * np.eye(len(clustered_syms), dtype=np.float64)
        np.fill_diagonal(corr_shrunk, 1.0)

        dist_sq = np.clip(0.5 * (1.0 - corr_shrunk), 0.0, 1.0)
        dist = np.sqrt(dist_sq)
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)

        condensed = squareform(dist, checks=False)
        eff_k = min(self.cfg.n_clusters, len(clustered_syms))
        z_mat = linkage(condensed, method=self.cfg.linkage_method)
        raw_labels = fcluster(z_mat, t=eff_k, criterion="maxclust")

        canonical = _canonicalize_cluster_labels(clustered_syms, raw_labels)
        cluster_map: dict[str, str] = dict(canonical)
        for s in unclustered_syms:
            cluster_map[s] = UNCLUSTERED_LABEL

        # Compute trailing volatility per cluster and split into 2 deterministic meta-clusters
        vol_sub = sub[clustered_syms].iloc[-self.cfg.vol_window_days :]
        sym_vols = vol_sub.std(axis=0, ddof=1).fillna(0.0)

        cluster_members: dict[str, list[str]] = {}
        for s in clustered_syms:
            cluster_members.setdefault(cluster_map[s], []).append(s)

        cluster_vols: dict[str, float] = {}
        for cid, members in sorted(cluster_members.items()):
            cluster_vols[cid] = float(sym_vols.loc[members].mean())

        ordered_cids = sorted(cluster_vols.keys(), key=lambda c: (cluster_vols[c], c))
        n_low = len(ordered_cids) // 2
        low_set = set(ordered_cids[:n_low])

        meta_cluster_map: dict[str, str] = {}
        for s in clustered_syms:
            cid = cluster_map[s]
            meta_cluster_map[s] = META_LOW_VOL if cid in low_set else META_HIGH_VOL
        for s in unclustered_syms:
            meta_cluster_map[s] = UNCLUSTERED_LABEL

        return StockClusterSnapshot(
            asof_date=ts,
            cluster_map=cluster_map,
            meta_cluster_map=meta_cluster_map,
            cluster_vols=cluster_vols,
            n_clustered_stocks=len(clustered_syms),
            n_unclustered_stocks=len(unclustered_syms),
        )


def _rank_zscore_series(s: pd.Series) -> pd.Series:
    """Convert a 1-D cross-sectional Series into zero-mean unit-std rank z-scores."""
    numeric = pd.to_numeric(s, errors="coerce").astype(np.float64)
    valid = numeric[np.isfinite(numeric)]
    if len(valid) < 2 or is_constant_1d(valid.to_numpy(dtype=np.float64)):
        return pd.Series(0.0, index=s.index, dtype=np.float64)
    ranks = valid.rank(method="average")
    ranks_arr = ranks.to_numpy(dtype=np.float64)
    if is_constant_1d(ranks_arr):
        return pd.Series(0.0, index=s.index, dtype=np.float64)
    std = float(ranks.std(ddof=0))
    if not np.isfinite(std) or std <= 0.0:
        return pd.Series(0.0, index=s.index, dtype=np.float64)
    z = (ranks - float(ranks.mean())) / std
    return z.reindex(s.index).fillna(0.0).astype(np.float64)


def neutralize_by_group(
    factor_frame: pd.DataFrame,
    group_map: Mapping[str, str],
    min_group_size: int = 3,
) -> pd.DataFrame:
    """Cross-sectionally rank-zscore each factor within its assigned group.

    Groups smaller than ``min_group_size`` or labeled ``C_UNCLUSTERED`` fall back
    to global cross-sectional rank-zscores so small/outlier groups are not distorted.
    """
    if factor_frame.empty:
        return factor_frame.copy()

    df = factor_frame.astype(np.float64)
    syms = df.index.astype(str)
    groups = pd.Series(
        [str(group_map.get(s, UNCLUSTERED_LABEL)) for s in syms],
        index=df.index,
        dtype=object,
    )

    global_z = df.apply(_rank_zscore_series, axis=0)
    out = global_z.copy()

    for grp_id, grp_idx in groups.groupby(groups).groups.items():
        if grp_id == UNCLUSTERED_LABEL or len(grp_idx) < min_group_size:
            continue
        sub = df.loc[grp_idx]
        z_sub = sub.apply(_rank_zscore_series, axis=0)
        out.loc[grp_idx] = z_sub

    return out


def blend_industry_and_cluster_neutralization(
    factor_frame: pd.DataFrame,
    industry_map: Mapping[str, str],
    cluster_map: Mapping[str, str],
    cluster_blend: float = 0.50,
    min_group_size: int = 3,
) -> pd.DataFrame:
    """Blend static industry neutralization with dynamic stock-cluster neutralization."""
    if not (0.0 <= cluster_blend <= 1.0):
        raise ValueError(f"cluster_blend must be in [0, 1], got {cluster_blend}")
    if factor_frame.empty:
        return factor_frame.copy()

    if cluster_blend <= 0.0:
        return neutralize_by_group(factor_frame, industry_map, min_group_size=min_group_size)
    if cluster_blend >= 1.0:
        return neutralize_by_group(factor_frame, cluster_map, min_group_size=min_group_size)

    z_ind = neutralize_by_group(factor_frame, industry_map, min_group_size=min_group_size)
    z_clu = neutralize_by_group(factor_frame, cluster_map, min_group_size=min_group_size)
    return ((1.0 - cluster_blend) * z_ind + cluster_blend * z_clu).astype(np.float64)
