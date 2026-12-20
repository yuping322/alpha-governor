"""Base factor interfaces and strictly causal MultiIndex (date, symbol) operators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorSpec:
    """Immutable specification metadata for a Super-Factor."""

    factor_id: str
    version: str
    group_id: str
    name: str
    horizon_days: int
    track: str
    direction: int = 1
    description: str = ""


class BaseFactor(ABC):
    """Abstract base class for all strictly causal factors."""

    spec: FactorSpec

    @abstractmethod
    def compute(self, panel: pd.DataFrame) -> pd.Series:
        """Compute factor values on a MultiIndex (date, symbol) panel.

        Parameters
        ----------
        panel : pd.DataFrame
            Market/fundamental panel indexed by MultiIndex ``(date, symbol)``.

        Returns
        -------
        pd.Series
            Factor values indexed by ``(date, symbol)``, strictly causal at each date.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"factor_id={self.spec.factor_id!r}, "
            f"track={self.spec.track!r}, "
            f"horizon_days={self.spec.horizon_days})"
        )


# ---------------------------------------------------------------------------
# Internal helpers for safe MultiIndex (date, symbol) vectorization
# ---------------------------------------------------------------------------


def _validate_multiindex(s: pd.Series) -> None:
    if not isinstance(s.index, pd.MultiIndex) or s.index.nlevels != 2:
        raise ValueError(
            "Expected a pandas Series with a 2-level MultiIndex (date, symbol)."
        )


def _clean_series(s: pd.Series) -> pd.Series:
    """Convert to float64 and replace +/-inf with NaN."""
    _validate_multiindex(s)
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return pd.Series(arr, index=s.index, name=s.name)


def _to_wide(s: pd.Series) -> tuple[pd.DataFrame, pd.MultiIndex]:
    """Unstack a (date, symbol) Series into a date-sorted (date x symbol) DataFrame."""
    cleaned = _clean_series(s)
    wide = cleaned.unstack(level=1)
    wide = wide.sort_index(axis=0)
    return wide, s.index


def _from_wide(
    wide: pd.DataFrame,
    original_index: pd.MultiIndex,
    name: Optional[str] = None,
) -> pd.Series:
    """Stack a (date x symbol) DataFrame back to the exact original MultiIndex."""
    stacked = wide.stack(future_stack=True)
    out = stacked.reindex(original_index).astype(np.float64)
    arr = out.to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return pd.Series(arr, index=original_index, name=name)


# ---------------------------------------------------------------------------
# Cross-sectional operators (level 0 = date)
# ---------------------------------------------------------------------------


def cs_rank(s: pd.Series) -> pd.Series:
    """Cross-sectional percentile rank in (0, 1] per date, ignoring NaNs/infs."""
    cleaned = _clean_series(s)
    ranked = cleaned.groupby(level=0).rank(pct=True, na_option="keep")
    return ranked.astype(np.float64)


def cs_zscore(s: pd.Series, clip: Optional[float] = None) -> pd.Series:
    """Cross-sectional z-score per date, handling zero-std and NaNs/infs cleanly."""
    cleaned = _clean_series(s)
    grouped = cleaned.groupby(level=0)
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0.0, np.nan)
    z = (cleaned - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)
    if clip is not None:
        z = z.clip(lower=-abs(clip), upper=abs(clip))
    return z.astype(np.float64)


def ind_neutralize(s: pd.Series, industry: pd.Series) -> pd.Series:
    """Cross-sectional industry neutralization (demean within each date x industry)."""
    cleaned = _clean_series(s)
    ind_aligned = industry.reindex(cleaned.index)
    date_level = cleaned.index.get_level_values(0)
    ind_mean = cleaned.groupby([date_level, ind_aligned], observed=True).transform("mean")
    out = cleaned - ind_mean
    # Where industry is missing, keep result as NaN to avoid un-neutralized leakage
    out = out.where(ind_aligned.notna(), np.nan)
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float64)


# ---------------------------------------------------------------------------
# Strictly causal time-series operators (per symbol, sorted by date)
# ---------------------------------------------------------------------------


def ts_mean(s: pd.Series, w: int, min_periods: Optional[int] = None) -> pd.Series:
    """Strictly causal rolling mean over `w` periods per symbol."""
    if w < 1:
        raise ValueError("Window `w` must be >= 1.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    res = wide.rolling(window=w, min_periods=mp).mean()
    return _from_wide(res, orig_idx, name=s.name)


def ts_std(s: pd.Series, w: int, min_periods: Optional[int] = None) -> pd.Series:
    """Strictly causal rolling sample standard deviation over `w` periods per symbol."""
    if w < 2:
        raise ValueError("Window `w` must be >= 2 for standard deviation.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    res = wide.rolling(window=w, min_periods=mp).std(ddof=1)
    return _from_wide(res, orig_idx, name=s.name)


def ts_delta(s: pd.Series, w: int) -> pd.Series:
    """Strictly causal lag difference s(t) - s(t - w) per symbol."""
    if w < 1:
        raise ValueError("Window `w` must be >= 1.")
    wide, orig_idx = _to_wide(s)
    res = wide.diff(periods=w)
    return _from_wide(res, orig_idx, name=s.name)


def ts_sum(s: pd.Series, w: int, min_periods: Optional[int] = None) -> pd.Series:
    """Strictly causal rolling sum over `w` periods per symbol."""
    if w < 1:
        raise ValueError("Window `w` must be >= 1.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    res = wide.rolling(window=w, min_periods=mp).sum()
    return _from_wide(res, orig_idx, name=s.name)


def ts_max(s: pd.Series, w: int, min_periods: Optional[int] = None) -> pd.Series:
    """Strictly causal rolling maximum over `w` periods per symbol."""
    if w < 1:
        raise ValueError("Window `w` must be >= 1.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    res = wide.rolling(window=w, min_periods=mp).max()
    return _from_wide(res, orig_idx, name=s.name)


def ts_corr(
    s1: pd.Series,
    s2: pd.Series,
    w: int,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """Strictly causal rolling Pearson correlation between `s1` and `s2` per symbol."""
    if w < 2:
        raise ValueError("Window `w` must be >= 2 for correlation.")
    mp = w if min_periods is None else min_periods
    wide1, orig_idx = _to_wide(s1)
    wide2, _ = _to_wide(s2)
    wide1, wide2 = wide1.align(wide2, join="outer")
    res = wide1.rolling(window=w, min_periods=mp).corr(wide2)
    res = res.replace([np.inf, -np.inf], np.nan).clip(lower=-1.0, upper=1.0)
    return _from_wide(res, orig_idx, name=s1.name)


def ts_skew(s: pd.Series, w: int, min_periods: Optional[int] = None) -> pd.Series:
    """Strictly causal rolling sample skewness (adjusted Fisher-Pearson) per symbol.

    Computed strictly within each rolling window so future observations never
    affect past outputs (even at floating-point precision).
    """
    if w < 3:
        raise ValueError("Window `w` must be >= 3 for skewness.")
    mp = max(3, w if min_periods is None else min_periods)
    wide, orig_idx = _to_wide(s)
    arr = wide.to_numpy(dtype=np.float64, copy=False)
    n_dates, n_syms = arr.shape
    out_arr = np.full((n_dates, n_syms), np.nan, dtype=np.float64)

    if n_dates > 0 and n_syms > 0:
        padded = np.vstack([np.full((w - 1, n_syms), np.nan, dtype=np.float64), arr])
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w, axis=0)
        valid = np.isfinite(windows)
        n = valid.sum(axis=-1).astype(np.float64)
        safe_vals = np.where(valid, windows, 0.0)
        mean = safe_vals.sum(axis=-1) / np.where(n > 0.0, n, 1.0)
        diff = np.where(valid, windows - mean[:, :, None], 0.0)
        m2 = (diff ** 2).sum(axis=-1) / np.where(n > 0.0, n, 1.0)
        m3 = (diff ** 3).sum(axis=-1) / np.where(n > 0.0, n, 1.0)
        valid_mask = (n >= mp) & (m2 > 1e-18)
        n_safe = np.where(valid_mask, n, 3.0)
        m2_safe = np.where(valid_mask, m2, 1.0)
        adj = np.sqrt(n_safe * (n_safe - 1.0)) / (n_safe - 2.0)
        skew = adj * (m3 / (m2_safe ** 1.5))
        out_arr = np.where(valid_mask, skew, np.nan)

    res = pd.DataFrame(out_arr, index=wide.index, columns=wide.columns)
    return _from_wide(res, orig_idx, name=s.name)


def ts_autocorr(
    s: pd.Series,
    w: int,
    lag: int = 1,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """Strictly causal rolling lag-k autocorrelation over `w` periods per symbol."""
    if w < 3:
        raise ValueError("Window `w` must be >= 3 for autocorrelation.")
    if lag < 1:
        raise ValueError("Lag must be >= 1.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    shifted = wide.shift(periods=lag)
    res = wide.rolling(window=w, min_periods=mp).corr(shifted)
    res = res.replace([np.inf, -np.inf], np.nan).clip(lower=-1.0, upper=1.0)
    return _from_wide(res, orig_idx, name=s.name)


def ts_decay_linear(
    s: pd.Series,
    w: int,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """Strictly causal linearly decaying weighted moving average over `w` periods.

    Weights increase linearly from oldest (1) to newest (w), normalized over
    valid (non-NaN) observations in each rolling window.
    """
    if w < 1:
        raise ValueError("Window `w` must be >= 1.")
    mp = w if min_periods is None else min_periods
    wide, orig_idx = _to_wide(s)
    arr = wide.to_numpy(dtype=np.float64, copy=False)
    n_dates, n_syms = arr.shape
    out_arr = np.full((n_dates, n_syms), np.nan, dtype=np.float64)

    if n_dates > 0 and n_syms > 0:
        weights = np.arange(1, w + 1, dtype=np.float64)
        # Pad the top with (w - 1) NaN rows so every date t has a window of length w
        padded = np.vstack([np.full((w - 1, n_syms), np.nan, dtype=np.float64), arr])
        # Shape: (n_dates, n_syms, w)
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w, axis=0)
        valid = np.isfinite(windows)
        valid_counts = valid.sum(axis=-1)
        safe_vals = np.where(valid, windows, 0.0)
        weighted_sum = np.einsum("ijk,k->ij", safe_vals, weights)
        weight_denom = np.einsum("ijk,k->ij", valid.astype(np.float64), weights)
        mask = (valid_counts >= mp) & (weight_denom > 0.0)
        out_arr = np.where(mask, weighted_sum / np.where(mask, weight_denom, 1.0), np.nan)

    res = pd.DataFrame(out_arr, index=wide.index, columns=wide.columns)
    return _from_wide(res, orig_idx, name=s.name)
