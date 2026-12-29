"""Zero-random-seed rolling stock-space hierarchical clustering and neutralization (v11.1).

Implements strictly causal, permutation-invariant stock clustering on trailing
residualized returns with:
- Daily cross-sectional OLS residualization (Market + SW-L1 + ln(circ_mv)) + 4-MAD winsorization
- Analytical dual-SVD Ledoit-Wolf shrinkage (or fixed shrinkage_lambda)
- Cluster cardinality guardrails (min_cluster_size merge / max_cluster_size split)
- Hungarian optimal Jaccard cluster-ID alignment across rebalances
- 2-step hysteresis + ARI structural-drift trigger
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from .._numerics import is_constant_1d
from .._validation import (
    reject_bool_numeric,
    require_bool,
    require_float,
    require_int,
    validate_datetime_index,
    validate_naive_timestamp,
)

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
    # v11.1 upgrades (all defaulted to preserve v11.0 backward compatibility)
    winsorize_mad: float = 0.0
    use_ledoit_wolf: bool = False
    min_cluster_size: int = 1
    max_cluster_size: int | None = None
    min_jaccard_align: float = 0.30
    hysteresis_confirm_steps: int = 1
    ari_drift_threshold: float = 0.35

    def __post_init__(self) -> None:
        for iname in (
            "lookback_days",
            "n_clusters",
            "vol_window_days",
            "min_cluster_size_for_neutralize",
            "min_cluster_size",
            "hysteresis_confirm_steps",
        ):
            ival = getattr(self, iname)
            if isinstance(ival, bool) or not isinstance(ival, int) or ival < 1:
                raise ValueError(f"{iname} must be an int >= 1; got {ival!r}")
        if self.max_cluster_size is not None:
            if isinstance(self.max_cluster_size, bool) or not isinstance(self.max_cluster_size, int):
                raise ValueError(f"max_cluster_size must be an int or None; got {self.max_cluster_size!r}")
            if self.max_cluster_size < self.min_cluster_size:
                raise ValueError(
                    f"max_cluster_size ({self.max_cluster_size}) must be >= "
                    f"min_cluster_size ({self.min_cluster_size})"
                )
        if isinstance(self.winsorize_mad, bool) or not np.isfinite(float(self.winsorize_mad)) or self.winsorize_mad < 0.0:
            raise ValueError(f"winsorize_mad must be finite and >= 0; got {self.winsorize_mad!r}")
        if isinstance(self.min_jaccard_align, bool) or not (0.0 <= float(self.min_jaccard_align) <= 1.0):
            raise ValueError(f"min_jaccard_align must be in [0, 1]; got {self.min_jaccard_align!r}")
        if isinstance(self.ari_drift_threshold, bool) or not (-1.0 <= float(self.ari_drift_threshold) <= 1.0):
            raise ValueError(f"ari_drift_threshold must be in [-1, 1]; got {self.ari_drift_threshold!r}")
        require_float(self.min_coverage_ratio, "min_coverage_ratio", min_exclusive=0.0, max_value=1.0)
        require_float(self.shrinkage_lambda, "shrinkage_lambda", min_value=0.0, max_value=1.0)
        if self.linkage_method not in ("ward", "average"):
            raise ValueError(f"linkage_method must be 'ward' or 'average'; got {self.linkage_method!r}")
        require_bool(self.remove_market_beta, "remove_market_beta")
        require_bool(self.use_ledoit_wolf, "use_ledoit_wolf")


@dataclass(frozen=True)
class StockClusterSnapshot:
    """Point-in-time stock cluster assignment snapshot."""

    asof_date: pd.Timestamp
    cluster_map: dict[str, str]
    meta_cluster_map: dict[str, str]
    cluster_vols: dict[str, float]
    n_clustered_stocks: int
    n_unclustered_stocks: int
    ari_vs_prev: float | None = None
    aligned_from_prev: bool = False
    ledoit_wolf_delta: float | None = None


def _winsorize_mad_1d(vals: np.ndarray, mad_mult: float = 4.0) -> np.ndarray:
    """Winsorize a 1D cross-section at median +/- mad_mult * 1.4826 * MAD."""
    if mad_mult <= 0.0:
        return vals
    fin = np.isfinite(vals)
    if int(np.sum(fin)) < 4:
        return vals
    sub = vals[fin]
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 1e-12:
        return vals
    lo = med - mad_mult * mad
    hi = med + mad_mult * mad
    out = vals.copy()
    out[fin] = np.clip(sub, lo, hi)
    return out


def residualize_returns_ols(
    returns_mat: np.ndarray,
    *,
    industry_labels: Sequence[str] | None = None,
    log_circ_mv: np.ndarray | None = None,
    winsorize_mad: float = 4.0,
) -> np.ndarray:
    """Daily cross-sectional OLS residualization on Intercept + SW-L1 dummies + ln(circ_mv).

    Applies 4-MAD cross-sectional winsorization before regression to prevent
    limit-up/down or idiosyncratic outliers from distorting OLS betas.
    """
    winsorize_mad = require_float(winsorize_mad, "winsorize_mad", min_value=0.0)
    reject_bool_numeric(returns_mat, "returns_mat")
    arr = np.asarray(returns_mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"returns_mat must be 2D; got shape {arr.shape}")
    n_days, n_stocks = arr.shape
    out = np.where(np.isfinite(arr), arr, np.nan)

    # Build static design matrix X (n_stocks x p)
    cols: list[np.ndarray] = [np.ones(n_stocks, dtype=np.float64)]
    if log_circ_mv is not None:
        reject_bool_numeric(log_circ_mv, "log_circ_mv")
    if log_circ_mv is not None and log_circ_mv.size == n_stocks:
        mv = np.asarray(log_circ_mv, dtype=np.float64)
        fin_mv = np.isfinite(mv)
        if int(np.sum(fin_mv)) >= 4:
            mv_clean = np.where(fin_mv, mv, float(np.nanmedian(mv[fin_mv])))
            mv_max = float(np.max(np.abs(mv_clean)))
            mv_work = mv_clean / mv_max if mv_max > 1e100 else mv_clean
            mv_std = float(np.std(mv_work))
            mv_thresh = 1e-12 / mv_max if mv_max > 1e100 else 1e-12
            if np.isfinite(mv_std) and mv_std > mv_thresh:
                cols.append((mv_work - float(np.mean(mv_work))) / mv_std)

    if industry_labels is not None and len(industry_labels) == n_stocks:
        clean_ind = ["" if (x is None or (not isinstance(x, str) and bool(pd.isna(x)))) else str(x).strip() for x in industry_labels]
        uniq = sorted({x for x in clean_ind if x})
        # Drop 1 reference dummy to avoid collinearity with intercept
        for lbl in uniq[1:]:
            d_col = np.array([1.0 if x == lbl else 0.0 for x in clean_ind], dtype=np.float64)
            if int(np.sum(d_col)) >= 2:
                cols.append(d_col)

    X_full = np.column_stack(cols)
    ridge_eye = 1e-6 * np.eye(X_full.shape[1], dtype=np.float64)

    for t in range(n_days):
        row = out[t]
        if winsorize_mad > 0.0:
            row = _winsorize_mad_1d(row, mad_mult=winsorize_mad)
        fin = np.isfinite(row)
        if int(np.sum(fin)) <= X_full.shape[1] + 2:
            out[t] = row
            continue
        Xt = X_full[fin]
        yt = row[fin]
        try:
            beta = np.linalg.solve(Xt.T @ Xt + ridge_eye, Xt.T @ yt)
            resid = yt - Xt @ beta
            row_out = np.full(n_stocks, np.nan, dtype=np.float64)
            row_out[fin] = resid
            out[t] = row_out
        except np.linalg.LinAlgError:
            out[t] = row
    return out


def ledoit_wolf_shrinkage_dual(standardized_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage of correlation matrix toward Identity via dual Gram trick.

    Computes optimal shrinkage intensity ``delta* in [0, 1]`` in ``O(T^2 * N)``
    without allocating intermediate ``N x N x T`` tensors.
    """
    reject_bool_numeric(standardized_mat, "standardized_mat")
    z_mat = np.asarray(standardized_mat, dtype=np.float64)
    if z_mat.ndim != 2:
        raise ValueError(f"standardized_mat must be 2D; got shape {z_mat.shape}")
    n_days, n_stocks = z_mat.shape
    if n_days < 3 or n_stocks < 2:
        return np.eye(n_stocks, dtype=np.float64), 1.0

    z_clean = np.where(np.isfinite(z_mat), z_mat, 0.0).astype(np.float64)
    max_abs = float(np.max(np.abs(z_clean)))
    if max_abs <= 1e-12:
        return np.eye(n_stocks, dtype=np.float64), 1.0
    if max_abs > 1e70:
        z_clean = z_clean / max_abs

    # Sample correlation matrix S = (1/T) Z^T Z
    S = (z_clean.T @ z_clean) / float(n_days)
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 1.0)

    # Target F = Identity (unit diagonal, zero off-diagonal)
    # ||S - I||_F^2 = sum_{i!=j} S_ij^2
    diff = S - np.eye(n_stocks, dtype=np.float64)
    gamma = float(np.sum(diff ** 2))
    if not np.isfinite(gamma) or gamma <= 1e-12:
        return np.eye(n_stocks, dtype=np.float64), 1.0

    # Dual-matrix identity for sum_{i,j} Var(z_ti * z_tj) / T:
    row_sq_sums = np.sum(z_clean ** 2, axis=1)  # (T,)
    with np.errstate(over="ignore", invalid="ignore"):
        pi_sum = float(np.sum(row_sq_sums ** 2) / float(n_days ** 2) - np.sum(S ** 2) / float(n_days))
    delta = float(np.clip(pi_sum / gamma, 0.0, 1.0)) if np.isfinite(pi_sum) else 0.20

    shrunk = (1.0 - delta) * S + delta * np.eye(n_stocks, dtype=np.float64)
    shrunk = 0.5 * (shrunk + shrunk.T)
    shrunk = np.clip(shrunk, -1.0, 1.0)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk, delta


def compute_adjusted_rand_index(
    map_a: Mapping[str, str],
    map_b: Mapping[str, str],
) -> float:
    """Compute Adjusted Rand Index (ARI) between two cluster label mappings on common clustered symbols."""
    def _norm_cid(val: object) -> str:
        if val is None or (not isinstance(val, str) and bool(pd.isna(val))):
            return UNCLUSTERED_LABEL
        s_val = str(val).strip()
        return s_val if s_val else UNCLUSTERED_LABEL

    norm_a = {s: _norm_cid(v) for s, v in map_a.items()}
    norm_b = {s: _norm_cid(v) for s, v in map_b.items()}
    common = sorted(
        s
        for s in (set(norm_a.keys()) & set(norm_b.keys()))
        if norm_a[s] != UNCLUSTERED_LABEL and norm_b[s] != UNCLUSTERED_LABEL
    )
    n = len(common)
    if n < 2:
        return 1.0

    la = [norm_a[s] for s in common]
    lb = [norm_b[s] for s in common]
    ua = {v: i for i, v in enumerate(sorted(set(la)))}
    ub = {v: i for i, v in enumerate(sorted(set(lb)))}
    cont = np.zeros((len(ua), len(ub)), dtype=np.float64)
    for a, b in zip(la, lb):
        cont[ua[a], ub[b]] += 1.0

    def _comb2(x: np.ndarray | float) -> np.ndarray | float:
        return x * (x - 1.0) * 0.5

    sum_ij = float(np.sum(_comb2(cont)))
    a_sums = np.sum(cont, axis=1)
    b_sums = np.sum(cont, axis=0)
    sum_a = float(np.sum(_comb2(a_sums)))
    sum_b = float(np.sum(_comb2(b_sums)))
    total_pairs = float(_comb2(float(n)))
    if total_pairs <= 0.0:
        return 1.0
    expected = (sum_a * sum_b) / total_pairs
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) <= 1e-12:
        return 1.0 if abs(sum_ij - expected) <= 1e-12 else 0.0
    return float((sum_ij - expected) / denom)


def align_clusters_hungarian(
    prev_map: Mapping[str, str],
    new_map: Mapping[str, str],
    *,
    min_jaccard: float = 0.30,
) -> dict[str, str]:
    """Align new cluster IDs to previous cluster IDs via Hungarian max-Jaccard matching."""
    min_jaccard = require_float(min_jaccard, "min_jaccard", min_value=0.0, max_value=1.0)
    def _norm_cid(val: object) -> str:
        if val is None or (not isinstance(val, str) and bool(pd.isna(val))):
            return UNCLUSTERED_LABEL
        s_val = str(val).strip()
        return s_val if s_val else UNCLUSTERED_LABEL

    clean_prev = {sym: _norm_cid(cid) for sym, cid in prev_map.items()}
    clean_new = {sym: _norm_cid(cid) for sym, cid in new_map.items()}

    prev_groups: dict[str, set[str]] = {}
    for sym, cid in clean_prev.items():
        if cid != UNCLUSTERED_LABEL:
            prev_groups.setdefault(cid, set()).add(sym)

    new_groups: dict[str, set[str]] = {}
    for sym, cid in clean_new.items():
        if cid != UNCLUSTERED_LABEL:
            new_groups.setdefault(cid, set()).add(sym)

    if not prev_groups or not new_groups:
        return dict(clean_new)

    prev_ids = sorted(prev_groups.keys())
    new_ids = sorted(new_groups.keys())
    jacc = np.zeros((len(new_ids), len(prev_ids)), dtype=np.float64)
    for i, nid in enumerate(new_ids):
        ns = new_groups[nid]
        for j, pid in enumerate(prev_ids):
            ps = prev_groups[pid]
            union = len(ns | ps)
            jacc[i, j] = (len(ns & ps) / float(union)) if union > 0 else 0.0

    row_ind, col_ind = linear_sum_assignment(-jacc)
    rename: dict[str, str] = {}
    used_prev: set[str] = set()
    for r, c in zip(row_ind, col_ind):
        if jacc[r, c] >= min_jaccard:
            rename[new_ids[r]] = prev_ids[c]
            used_prev.add(prev_ids[c])

    # Assign deterministic unused Cxx labels to any unmatched new clusters
    next_idx = 0
    for nid in new_ids:
        if nid not in rename:
            while f"C{next_idx:02d}" in used_prev:
                next_idx += 1
            lbl = f"C{next_idx:02d}"
            rename[nid] = lbl
            used_prev.add(lbl)
            next_idx += 1

    return {
        sym: (UNCLUSTERED_LABEL if cid == UNCLUSTERED_LABEL else rename[cid])
        for sym, cid in clean_new.items()
    }


def _enforce_cluster_cardinality(
    symbols: Sequence[str],
    raw_labels: np.ndarray,
    dist_mat: np.ndarray,
    *,
    min_size: int = 1,
    max_size: int | None = None,
    linkage_method: Literal["average", "ward"] = "ward",
) -> np.ndarray:
    """Merge clusters smaller than ``min_size`` and split clusters larger than ``max_size``."""
    labels = np.asarray(raw_labels, dtype=np.int64).copy()
    n = labels.size
    if n < 2:
        return labels

    # 1. Split oversized clusters deterministically
    if max_size is not None and max_size >= 2:
        next_label = int(np.max(labels)) + 1
        changed = True
        while changed:
            changed = False
            for cid in sorted(set(labels.tolist())):
                idx = np.flatnonzero(labels == cid)
                if idx.size > max_size and idx.size >= 4:
                    sub_dist = dist_mat[np.ix_(idx, idx)]
                    sub_cond = squareform(sub_dist, checks=False)
                    sub_z = linkage(sub_cond, method=linkage_method)
                    sub_lbl = fcluster(sub_z, t=2, criterion="maxclust")
                    if len(set(sub_lbl.tolist())) > 1:
                        labels[idx[sub_lbl == 2]] = next_label
                        next_label += 1
                        changed = True

    # 2. Merge tiny clusters (< min_size) into nearest valid cluster by mean distance
    if min_size > 1:
        for _ in range(len(set(labels.tolist()))):
            uniq, counts = np.unique(labels, return_counts=True)
            if uniq.size <= 1:
                break
            small = uniq[counts < min_size]
            if small.size == 0:
                break
            valid = uniq[counts >= min_size]
            if valid.size == 0:
                # Merge smallest into largest
                valid = np.array([uniq[int(np.argmax(counts))]], dtype=np.int64)
            # Deterministic order: smallest cluster ID first
            cid = int(small[0])
            idx_s = np.flatnonzero(labels == cid)
            best_target = int(valid[0])
            best_d = float("inf")
            for tid in valid.tolist():
                if int(tid) == cid:
                    continue
                idx_t = np.flatnonzero(labels == int(tid))
                d = float(np.mean(dist_mat[np.ix_(idx_s, idx_t)]))
                if d < best_d - 1e-12:
                    best_d = d
                    best_target = int(tid)
            labels[idx_s] = best_target

    return labels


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
    """Strict-PIT, zero-random-seed hierarchical stock clusterer (v11.1)."""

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
        if self.cfg.linkage_method not in ("ward", "average"):
            raise ValueError(f"linkage_method must be 'ward' or 'average', got {self.cfg.linkage_method!r}")
        if self.cfg.vol_window_days < 2:
            raise ValueError(f"vol_window_days must be >= 2, got {self.cfg.vol_window_days}")
        if self.cfg.min_cluster_size_for_neutralize < 1:
            raise ValueError(
                f"min_cluster_size_for_neutralize must be >= 1, got {self.cfg.min_cluster_size_for_neutralize}"
            )
        if self.cfg.min_cluster_size < 1:
            raise ValueError(f"min_cluster_size must be >= 1, got {self.cfg.min_cluster_size}")
        if self.cfg.max_cluster_size is not None and self.cfg.max_cluster_size < 2:
            raise ValueError(f"max_cluster_size must be >= 2, got {self.cfg.max_cluster_size}")
        if self.cfg.hysteresis_confirm_steps < 1:
            raise ValueError(
                f"hysteresis_confirm_steps must be >= 1, got {self.cfg.hysteresis_confirm_steps}"
            )
        # Internal hysteresis migration tracker: sym -> (proposed_cid, consecutive_count)
        self._pending_migrations: dict[str, tuple[str, int]] = {}
        self._last_asof_date: pd.Timestamp | None = None
        self._pre_last_pending_migrations: dict[str, tuple[str, int]] = {}

    def reset_hysteresis(self) -> None:
        """Clear pending cluster migration counters."""
        self._pending_migrations.clear()
        self._last_asof_date = None
        self._pre_last_pending_migrations.clear()

    def fit_asof(
        self,
        returns_wide: pd.DataFrame,
        asof_date: Any,
        eligible_symbols: Sequence[str] | None = None,
        market_returns: pd.Series | None = None,
        *,
        industry_map: Mapping[str, str] | None = None,
        log_circ_mv: Mapping[str, float] | pd.Series | None = None,
        prev_cluster_map: Mapping[str, str] | None = None,
    ) -> StockClusterSnapshot:
        """Fit stock clusters using strictly causal data ``date <= asof_date``."""
        ts = validate_naive_timestamp(asof_date, "asof_date")
        reject_bool_numeric(returns_wide, "returns_wide")
        if market_returns is not None:
            reject_bool_numeric(market_returns, "market_returns")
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

        validate_datetime_index(returns_wide.index, "returns_wide")
        idx = pd.to_datetime(returns_wide.index)
        validate_datetime_index(idx, "returns_wide")
        if returns_wide.columns.astype(str).has_duplicates:
            raise ValueError("returns_wide contains duplicate symbol columns")
        causal_df = returns_wide.loc[idx <= ts].copy()
        causal_df.index = idx[idx <= ts]
        if not causal_df.index.is_monotonic_increasing:
            causal_df = causal_df.sort_index(kind="mergesort")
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

        mat = finite_sub[clustered_syms].to_numpy(dtype=np.float64, copy=True)

        # v11.1 Cross-sectional OLS residualization (SW-L1 + ln(circ_mv) + 4-MAD winsor)
        if industry_map is not None or log_circ_mv is not None or self.cfg.winsorize_mad > 0.0:
            ind_list = (
                [
                    ""
                    if (raw_ind is None or pd.isna(raw_ind))
                    else str(raw_ind).strip()
                    for raw_ind in (industry_map.get(s, "") for s in clustered_syms)
                ]
                if industry_map is not None
                else None
            )
            mv_arr: np.ndarray | None = None
            if log_circ_mv is not None:
                if isinstance(log_circ_mv, pd.Series):
                    mv_lookup = log_circ_mv.to_dict()
                else:
                    mv_lookup = dict(log_circ_mv)
                mv_arr = np.array(
                    [
                        float(v)
                        if (v is not None and not isinstance(v, (bool, np.bool_)) and np.isfinite(float(v)))
                        else np.nan
                        for v in (mv_lookup.get(s, np.nan) for s in clustered_syms)
                    ],
                    dtype=np.float64,
                )
            mat = residualize_returns_ols(
                mat,
                industry_labels=ind_list,
                log_circ_mv=mv_arr,
                winsorize_mad=self.cfg.winsorize_mad,
            )

        def _safe_nanmean(arr: np.ndarray, axis: int) -> np.ndarray:
            fin_m = np.isfinite(arr)
            cnt_m = fin_m.sum(axis=axis)
            sum_m = np.where(fin_m, arr, 0.0).sum(axis=axis)
            out_m = np.full(cnt_m.shape, np.nan, dtype=np.float64)
            np.divide(sum_m, cnt_m, out=out_m, where=cnt_m > 0)
            return out_m

        # Residualize against market return to isolate thematic/style co-movement
        if self.cfg.remove_market_beta:
            def _safe_row_nanmean(arr: np.ndarray) -> np.ndarray:
                out_mean = np.full(arr.shape[0], np.nan, dtype=np.float64)
                valid_rows = np.any(np.isfinite(arr), axis=1)
                if np.any(valid_rows):
                    out_mean[valid_rows] = np.nanmean(arr[valid_rows], axis=1)
                return out_mean

            if market_returns is not None and not market_returns.empty:
                validate_datetime_index(market_returns.index, "market_returns")
                mkt_clean = market_returns.copy()
                mkt_clean.index = pd.to_datetime(mkt_clean.index)
                validate_datetime_index(mkt_clean.index, "market_returns")
                mkt_series = mkt_clean.reindex(window_df.index).astype(np.float64)
                mkt = mkt_series.to_numpy(dtype=np.float64)
                if np.isfinite(mkt).sum() < min_obs:
                    mkt = _safe_nanmean(mat, axis=1)
            else:
                mkt = _safe_nanmean(mat, axis=1)

            mkt_finite = np.isfinite(mkt)
            if mkt_finite.sum() >= 10 and not is_constant_1d(mkt[mkt_finite]):
                mkt_centered = np.where(mkt_finite, mkt - float(np.mean(mkt[mkt_finite])), 0.0)
                mkt_scale = float(np.max(np.abs(mkt_centered)))
                if mkt_scale > 0.0:
                    mkt_unit = mkt_centered / mkt_scale
                    mkt_var_u = float(np.sum(mkt_unit ** 2))
                    if np.isfinite(mkt_var_u) and mkt_var_u > 0.0:
                        col_means = np.nan_to_num(_safe_nanmean(mat, axis=0), nan=0.0)
                        centered = np.where(np.isfinite(mat), mat - col_means, 0.0)
                        col_scales = np.max(np.abs(centered), axis=0)
                        safe_cs = np.where(col_scales > 1e100, col_scales, 1.0)
                        centered_s = centered / safe_cs
                        betas_u = ((mkt_unit @ centered_s) / mkt_var_u) * safe_cs
                        mat = np.where(
                            np.isfinite(mat),
                            mat - np.outer(mkt_unit, betas_u),
                            np.nan,
                        )

        # Demean and fill residual NaNs with 0.0 for correlation computation
        col_means = np.nan_to_num(_safe_nanmean(mat, axis=0), nan=0.0)
        centered = np.where(np.isfinite(mat), mat - col_means, 0.0)
        col_max = np.max(np.abs(centered), axis=0)
        col_rescale = np.where(col_max > 1e100, col_max, 1.0)
        centered_safe = centered / col_rescale

        lw_delta: float | None = None
        if self.cfg.use_ledoit_wolf:
            col_stds = np.std(centered_safe, axis=0, ddof=0)
            std_thresh = np.where(col_max > 1e100, 1e-12 / col_rescale, 1e-12)
            safe_stds = np.where(np.isfinite(col_stds) & (col_stds > std_thresh), col_stds, 1.0)
            standardized = centered_safe / safe_stds
            corr_shrunk, lw_delta = ledoit_wolf_shrinkage_dual(standardized)
        else:
            norms = np.linalg.norm(centered_safe, axis=0)
            safe_norms = np.where(np.isfinite(norms) & (norms > 0.0), norms, 1.0)
            normed = centered_safe / safe_norms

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

        if self.cfg.min_cluster_size > 1 or self.cfg.max_cluster_size is not None:
            raw_labels = _enforce_cluster_cardinality(
                clustered_syms,
                raw_labels,
                dist,
                min_size=self.cfg.min_cluster_size,
                max_size=self.cfg.max_cluster_size,
                linkage_method=self.cfg.linkage_method,
            )

        canonical = _canonicalize_cluster_labels(clustered_syms, raw_labels)
        cluster_map = dict(canonical)
        for s in unclustered_syms:
            cluster_map[s] = UNCLUSTERED_LABEL

        # v11.1 Weekly Hungarian alignment + 2-step hysteresis + ARI structural-drift trigger
        ari_val: float | None = None
        aligned = False
        if prev_cluster_map is not None:
            if self._last_asof_date == ts:
                self._pending_migrations = dict(self._pre_last_pending_migrations)
            else:
                self._last_asof_date = ts
                self._pre_last_pending_migrations = dict(self._pending_migrations)
            cluster_map = align_clusters_hungarian(
                prev_cluster_map,
                cluster_map,
                min_jaccard=self.cfg.min_jaccard_align,
            )
            aligned = True
            ari_val = compute_adjusted_rand_index(prev_cluster_map, cluster_map)
            if (
                self.cfg.hysteresis_confirm_steps > 1
                and ari_val >= self.cfg.ari_drift_threshold
            ):
                stabilized: dict[str, str] = {}
                for s in clustered_syms:
                    new_cid = cluster_map[s]
                    old_cid = prev_cluster_map.get(s)
                    if old_cid is None or old_cid == UNCLUSTERED_LABEL or old_cid == new_cid:
                        self._pending_migrations.pop(s, None)
                        stabilized[s] = new_cid
                    else:
                        pend = self._pending_migrations.get(s)
                        if pend is not None and pend[0] == new_cid:
                            cnt = pend[1] + 1
                        else:
                            cnt = 1
                        if cnt >= self.cfg.hysteresis_confirm_steps:
                            self._pending_migrations.pop(s, None)
                            stabilized[s] = new_cid
                        else:
                            self._pending_migrations[s] = (new_cid, cnt)
                            stabilized[s] = old_cid
                for s in unclustered_syms:
                    self._pending_migrations.pop(s, None)
                    stabilized[s] = UNCLUSTERED_LABEL
                cluster_map = stabilized
            else:
                # Structural regime shift (ARI < threshold) or confirm_steps == 1: accept immediately
                self._pending_migrations.clear()

        # Compute trailing volatility per cluster and split into 2 deterministic meta-clusters
        vol_sub = finite_sub[clustered_syms].iloc[-self.cfg.vol_window_days :]
        vol_vals = vol_sub.to_numpy(dtype=np.float64)
        vol_fin = np.where(np.isfinite(vol_vals), vol_vals, np.nan)
        sym_vol_dict: dict[str, float] = {}
        for j, sym in enumerate(vol_sub.columns):
            col_v = vol_fin[:, j]
            col_v = col_v[np.isfinite(col_v)]
            if col_v.size < 2:
                sym_vol_dict[sym] = 0.0
                continue
            c_max = float(np.max(np.abs(col_v)))
            if c_max == 0.0:
                sym_vol_dict[sym] = 0.0
            elif c_max > 1e100:
                sym_vol_dict[sym] = float(np.std(col_v / c_max, ddof=1)) * c_max
            else:
                sym_vol_dict[sym] = float(np.std(col_v, ddof=1))
        sym_vols = pd.Series(sym_vol_dict, dtype=np.float64)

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
            ari_vs_prev=ari_val,
            aligned_from_prev=aligned,
            ledoit_wolf_delta=lw_delta,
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
    reject_bool_numeric(factor_frame, "factor_frame")
    if factor_frame.empty:
        return factor_frame.copy()

    min_group_size = require_int(min_group_size, "min_group_size", min_value=1)
    reject_bool_numeric(factor_frame, "factor_frame")
    if factor_frame.index.astype(str).has_duplicates:
        raise ValueError("factor_frame contains duplicate symbol labels")
    df = factor_frame.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    syms = df.index.astype(str)

    def _clean_lbl(val: object) -> str:
        if val is None or (not isinstance(val, str) and bool(pd.isna(val))):
            return UNCLUSTERED_LABEL
        s = str(val).strip()
        return s if s else UNCLUSTERED_LABEL

    groups = pd.Series(
        [_clean_lbl(group_map.get(s, UNCLUSTERED_LABEL)) for s in syms],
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
    cluster_blend = require_float(cluster_blend, "cluster_blend", min_value=0.0, max_value=1.0)
    min_group_size = require_int(min_group_size, "min_group_size", min_value=1)
    if factor_frame.empty:
        return factor_frame.copy()

    if cluster_blend <= 0.0:
        return neutralize_by_group(factor_frame, industry_map, min_group_size=min_group_size)
    if cluster_blend >= 1.0:
        return neutralize_by_group(factor_frame, cluster_map, min_group_size=min_group_size)

    z_ind = neutralize_by_group(factor_frame, industry_map, min_group_size=min_group_size)
    z_clu = neutralize_by_group(factor_frame, cluster_map, min_group_size=min_group_size)
    return ((1.0 - cluster_blend) * z_ind + cluster_blend * z_clu).astype(np.float64)
