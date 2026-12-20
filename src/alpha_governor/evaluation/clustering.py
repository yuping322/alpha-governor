"""Cross-sectional redundancy analysis, correlation penalty weighting, and orthogonalization."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .metrics import _resolve_date_level


def compute_cross_sectional_corr(super_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the average daily cross-sectional Spearman correlation matrix.

    Parameters
    ----------
    super_df : pd.DataFrame
        Factor matrix indexed by ``(date, asset)`` MultiIndex.

    Returns
    -------
    pd.DataFrame
        Symmetric ``(F, F)`` DataFrame of average daily Spearman correlations.
    """
    cols = list(super_df.columns)
    n_cols = len(cols)
    if super_df.empty or n_cols == 0:
        return pd.DataFrame(index=cols, columns=cols, dtype=np.float64)

    date_level = _resolve_date_level(super_df.index)
    corr_sum = np.zeros((n_cols, n_cols), dtype=np.float64)
    corr_cnt = np.zeros((n_cols, n_cols), dtype=np.int64)

    for _, grp in super_df.groupby(level=date_level, sort=True):
        if len(grp) < 3:
            continue
        day_corr = grp.rank(method="average").corr(method="pearson").to_numpy(dtype=np.float64)
        valid = np.isfinite(day_corr)
        corr_sum[valid] += day_corr[valid]
        corr_cnt[valid] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        avg_corr = np.where(corr_cnt > 0, corr_sum / corr_cnt, np.nan)

    avg_corr = 0.5 * (avg_corr + avg_corr.T)
    diag_valid = np.diag(corr_cnt) > 0
    for idx in range(n_cols):
        if diag_valid[idx]:
            avg_corr[idx, idx] = 1.0

    return pd.DataFrame(avg_corr, index=cols, columns=cols, dtype=np.float64)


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
            col_vals = arr[:, j]
            valid_idx = np.flatnonzero(np.isfinite(col_vals))
            if valid_idx.size == 0:
                continue
            k = max(1, int(np.ceil(valid_idx.size * top_pct)))
            if k >= valid_idx.size:
                top_mask[valid_idx, j] = 1.0
            else:
                order = np.argsort(col_vals[valid_idx], kind="mergesort")
                top_idx = valid_idx[order[-k:]]
                top_mask[top_idx, j] = 1.0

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
    diag_valid = np.diag(jaccard_cnt) > 0
    for idx in range(n_cols):
        if diag_valid[idx]:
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

    pairs: list[tuple[str, str, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            val = float(values[i, j])
            if np.isfinite(val) and abs(val) >= threshold:
                pairs.append((cols[i], cols[j], val))

    pairs.sort(key=lambda item: (-abs(item[2]), item[0], item[1]))
    return pairs


def compute_correlation_penalty(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.35,
    max_penalty: float = 0.75,
    active_ids: Sequence[str] | None = None,
) -> pd.Series:
    """Compute deterministic redundancy discount multipliers in ``[1 - max_penalty, 1.0]``.

    For each factor ``i``, accumulates excess absolute correlation above ``threshold``
    against all other active factors:
    ``redundancy_i = sum_{j != i} max(0, |corr_ij| - threshold) / (1 - threshold)``
    ``penalty_i = max(1 - max_penalty, 1 / (1 + redundancy_i))``

    Thus orthogonal factors retain ``1.0`` while a cluster of near-duplicate factors
    shares weight smoothly instead of double-counting the same alpha source.
    """
    if not (0.0 <= threshold < 1.0):
        raise ValueError(f"threshold must be in [0, 1), got {threshold}")
    if not (0.0 <= max_penalty < 1.0):
        raise ValueError(f"max_penalty must be in [0, 1), got {max_penalty}")

    if corr_matrix is None or corr_matrix.empty:
        return pd.Series(dtype=np.float64)

    cols = [str(c) for c in corr_matrix.columns]
    if active_ids is not None:
        keep = [str(c) for c in active_ids if str(c) in cols]
        if not keep:
            return pd.Series(dtype=np.float64)
        sub = corr_matrix.loc[keep, keep]
    else:
        sub = corr_matrix

    labels = [str(c) for c in sub.columns]
    vals = sub.to_numpy(dtype=np.float64)
    n = len(labels)
    floor = 1.0 - max_penalty
    denom = max(1.0 - threshold, 1e-6)

    penalties = np.ones(n, dtype=np.float64)
    for i in range(n):
        redundancy = 0.0
        for j in range(n):
            if i == j:
                continue
            cij = vals[i, j]
            if np.isfinite(cij):
                excess = abs(float(cij)) - threshold
                if excess > 0.0:
                    redundancy += excess / denom
        penalties[i] = max(floor, 1.0 / (1.0 + redundancy))

    return pd.Series(penalties, index=labels, dtype=np.float64)


def gram_schmidt_orthogonalize(
    super_df: pd.DataFrame,
    ordered_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Apply strictly cross-sectional Modified Gram-Schmidt orthogonalization per date.

    Preserves the first column unchanged (after centering/scaling) and sequentially
    projects out linear exposure to earlier columns using only same-date cross-sectional
    observations (zero lookahead across time).
    """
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
            mu = float(np.mean(v[valid]))
            v_work = np.where(valid, v - mu, 0.0)

            for u in basis:
                norm_sq = float(np.dot(u, u))
                if norm_sq > 1e-12:
                    proj = float(np.dot(v_work, u)) / norm_sq
                    v_work = v_work - proj * u

            v_res = np.where(valid, v_work, np.nan)
            sd = float(np.nanstd(v_res))
            if np.isfinite(sd) and sd > 1e-12:
                v_unit = np.where(valid, (v_res - float(np.nanmean(v_res))) / sd, np.nan)
                ortho_mat[:, j] = v_unit
                basis.append(np.where(valid, v_unit, 0.0))

        out.loc[grp.index, cols] = ortho_mat

    return out
