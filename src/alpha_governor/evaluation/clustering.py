"""Cross-sectional redundancy analysis & orthogonalization (backed by factor-evaluation)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from factor_evaluation import factor_correlation_matrix

from ..allocator.weights import compute_correlation_penalty
from .metrics import _resolve_date_level


def _resolve_asset_level(index: pd.MultiIndex, date_level: str | int) -> int:
    if isinstance(date_level, int):
        return 1 - date_level
    return next(i for i, n in enumerate(index.names) if n != date_level)


def compute_cross_sectional_corr(super_df: pd.DataFrame) -> pd.DataFrame:
    """Delegate average daily cross-sectional Spearman correlation to ``factor_evaluation``."""
    cols = list(super_df.columns)
    if super_df.empty or not cols:
        return pd.DataFrame(index=cols, columns=cols, dtype=np.float64)

    date_level = _resolve_date_level(super_df.index)
    asset_level = _resolve_asset_level(super_df.index, date_level)
    wide_map = {
        str(col): super_df[col].unstack(level=asset_level).sort_index()
        for col in cols
    }
    res = factor_correlation_matrix(
        wide_map,
        method="spearman",
        min_cross_section=3,
    )
    corr = res.correlation_matrix.reindex(index=[str(c) for c in cols], columns=[str(c) for c in cols])
    corr.index = cols
    corr.columns = cols
    arr = 0.5 * (corr.to_numpy(dtype=np.float64) + corr.to_numpy(dtype=np.float64).T)
    if res.n_dates == 0:
        # Preserve original behavior where no valid cross-sections yield NaN diagonal.
        np.fill_diagonal(arr, np.nan)
    return pd.DataFrame(arr, index=cols, columns=cols, dtype=np.float64)


def compute_top_overlap(
    super_df: pd.DataFrame,
    top_pct: float = 0.15,
) -> pd.DataFrame:
    """Compute the average daily Jaccard overlap of top-ranked asset picks."""
    if not (0.0 < top_pct <= 1.0):
        raise ValueError(f"top_pct must be in (0, 1], got {top_pct}")

    cols = list(super_df.columns)
    n_cols = len(cols)
    if super_df.empty or n_cols == 0:
        return pd.DataFrame(index=cols, columns=cols, dtype=np.float64)

    date_level = _resolve_date_level(super_df.index)
    jaccard_sum = np.zeros((n_cols, n_cols), dtype=np.float64)
    jaccard_cnt = np.zeros((n_cols, n_cols), dtype=np.int64)

    for _, grp in super_df.groupby(level=date_level, sort=True):
        n_rows = len(grp)
        if n_rows == 0:
            continue
        arr = grp.to_numpy(dtype=np.float64)
        top_mask = np.zeros((n_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            valid_idx = np.flatnonzero(np.isfinite(arr[:, j]))
            if valid_idx.size == 0:
                continue
            k = max(1, int(np.ceil(valid_idx.size * top_pct)))
            if k >= valid_idx.size:
                top_mask[valid_idx, j] = 1.0
            else:
                order = np.argsort(arr[valid_idx, j], kind="mergesort")
                top_mask[valid_idx[order[-k:]], j] = 1.0

        inter = top_mask.T @ top_mask
        counts = top_mask.sum(axis=0)
        union = counts[:, None] + counts[None, :] - inter
        valid = union > 0.0
        day_jaccard = np.zeros((n_cols, n_cols), dtype=np.float64)
        day_jaccard[valid] = inter[valid] / union[valid]
        jaccard_sum[valid] += day_jaccard[valid]
        jaccard_cnt[valid] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        avg_jaccard = np.where(jaccard_cnt > 0, jaccard_sum / jaccard_cnt, np.nan)
    avg_jaccard = 0.5 * (avg_jaccard + avg_jaccard.T)
    for idx in range(n_cols):
        if jaccard_cnt[idx, idx] > 0:
            avg_jaccard[idx, idx] = 1.0
    return pd.DataFrame(avg_jaccard, index=cols, columns=cols, dtype=np.float64)


def find_redundant_pairs(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.35,
) -> list[tuple[str, str, float]]:
    """Return unique off-diagonal factor pairs whose |correlation| >= threshold."""
    if corr_matrix.empty:
        return []
    cols = [str(c) for c in corr_matrix.columns]
    values = corr_matrix.to_numpy(dtype=np.float64)
    n = min(values.shape[0], values.shape[1])
    pairs = [
        (cols[i], cols[j], float(values[i, j]))
        for i in range(n)
        for j in range(i + 1, n)
        if np.isfinite(values[i, j]) and abs(float(values[i, j])) >= threshold
    ]
    pairs.sort(key=lambda item: (-abs(item[2]), item[0], item[1]))
    return pairs


def gram_schmidt_orthogonalize(
    super_df: pd.DataFrame,
    ordered_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Apply strictly cross-sectional Modified Gram-Schmidt orthogonalization per date."""
    if super_df.empty:
        return super_df.copy()
    cols = [str(c) for c in (ordered_cols if ordered_cols is not None else super_df.columns)]
    cols = [c for c in cols if c in super_df.columns]
    if not cols:
        return pd.DataFrame(index=super_df.index)

    date_level = _resolve_date_level(super_df.index)
    out = pd.DataFrame(np.nan, index=super_df.index, columns=cols, dtype=np.float64)

    for _, grp in super_df[cols].groupby(level=date_level, sort=True):
        if len(grp) < 3:
            continue
        basis: list[np.ndarray] = []
        raw_mat = grp.to_numpy(dtype=np.float64)
        ortho_mat = np.full_like(raw_mat, np.nan, dtype=np.float64)
        for j in range(len(cols)):
            v = raw_mat[:, j].copy()
            valid = np.isfinite(v)
            if valid.sum() < 3:
                continue
            v_work = np.where(valid, v - float(np.mean(v[valid])), 0.0)
            for u in basis:
                norm_sq = float(np.dot(u, u))
                if norm_sq > 1e-12:
                    v_work = v_work - (float(np.dot(v_work, u)) / norm_sq) * u
            v_res = np.where(valid, v_work, np.nan)
            sd = float(np.nanstd(v_res))
            if np.isfinite(sd) and sd > 1e-12:
                v_unit = np.where(valid, (v_res - float(np.nanmean(v_res))) / sd, np.nan)
                ortho_mat[:, j] = v_unit
                basis.append(np.where(valid, v_unit, 0.0))
        out.loc[grp.index, cols] = ortho_mat
    return out


__all__ = [
    "compute_correlation_penalty",
    "compute_cross_sectional_corr",
    "compute_top_overlap",
    "find_redundant_pairs",
    "gram_schmidt_orthogonalize",
]
