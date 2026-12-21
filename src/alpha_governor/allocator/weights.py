"""Factor sleeve allocation helpers migrated from factor-evaluation and evaluation layers.

Contains pure portfolio-construction / weight-allocation rules that belong in the
governor allocator (not in the stateless factor-evaluation library):
- ``shrunk_ir_weights``: strictly causal Empirical-Bayes shrunk-IR sleeve weights
- ``cluster_capped_weights``: simplex projection with hard cluster weight ceilings
- ``compute_correlation_penalty``: smooth intra-cluster redundancy penalty multipliers
- ``apply_crowding_discount``: piecewise-linear PIT crowding weight discounts
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd


def _validate_real_numeric_dtype(dtype: Any, name: str) -> None:
    if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype):
        raise TypeError(f"Parameter '{name}' must have a real numeric dtype, got {dtype}.")
    if pd.api.types.is_complex_dtype(dtype):
        raise TypeError(f"Parameter '{name}' must have a real numeric dtype, got {dtype}.")


def validate_and_sort_time_series(
    obj: pd.Series | pd.DataFrame,
    name: str,
) -> pd.Series | pd.DataFrame:
    """Validate unique index/columns, real numeric dtypes, tz-naive/non-NaT dates, and sort chronologically."""
    if not isinstance(obj, (pd.Series, pd.DataFrame)):
        raise TypeError(
            f"Parameter '{name}' must be a pandas Series or DataFrame, got {type(obj).__name__}."
        )
    idx = obj.index
    if not idx.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if isinstance(obj, pd.DataFrame):
        if not obj.columns.is_unique:
            raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")
        for col, dtype in zip(obj.columns, obj.dtypes, strict=True):
            _validate_real_numeric_dtype(dtype, f"{name}[{col!r}]")
    else:
        _validate_real_numeric_dtype(obj.dtype, name)
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            raise ValueError(f"Parameter '{name}' must have a timezone-naive date index.")
        if idx.isna().any():
            raise ValueError(f"Parameter '{name}' date index must not contain NaT values.")
    if len(idx) > 1 and not idx.is_monotonic_increasing:
        return obj.sort_index()
    return obj


def validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    """Validate a finite real parameter (rejecting booleans, NaN, inf, and complex numbers)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Parameter '{name}' must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Parameter '{name}' must be finite, got {result}.")
    if min_value is not None and result < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {result}.")
    if min_exclusive is not None and result <= min_exclusive:
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {result}.")
    if max_inclusive is not None and result > max_inclusive:
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {result}.")
    if max_exclusive is not None and result >= max_exclusive:
        raise ValueError(f"Parameter '{name}' must be < {max_exclusive}, got {result}.")
    return result


def validate_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate an integer parameter (rejecting booleans) with a lower bound."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Parameter '{name}' must be an integer, got {type(value).__name__}.")
    result = int(value)
    if result < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {result}.")
    return result


def validate_unique_axes(frame: Any, name: str) -> None:
    """Validate that a DataFrame has unique index and column labels."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Parameter '{name}' must be a pandas DataFrame, got {type(frame).__name__}.")
    if not frame.index.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if not frame.columns.is_unique:
        raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")


@dataclass(frozen=True, slots=True)
class ClusterWeightResult:
    """Result of enforcing hard cluster weight ceilings."""

    factor_weights: dict[str, float]
    cluster_weights: dict[str, float]
    capped_clusters: tuple[str, ...]
    max_cluster_weight: float


def shrunk_ir_weights(
    ic_frame: pd.DataFrame,
    *,
    expanding_weight: float = 0.75,
    rolling_window: int = 12,
    min_periods: int = 6,
    ema_alpha: float = 0.25,
    max_weight: float = 0.35,
    min_weight: float = 0.05,
    lag: int = 1,
) -> pd.DataFrame:
    """Compute strictly causal slow Empirical-Bayes shrunk-IR sleeve weights.

    At each date ``t``, only realized IC observations at index ``<= t - lag`` are
    used (guaranteeing zero lookahead when ``lag >= 1`` full holding period).
    """
    if not isinstance(ic_frame, pd.DataFrame) or ic_frame.empty:
        raise ValueError("ic_frame must be a non-empty DataFrame")
    validate_unique_axes(ic_frame, "ic_frame")
    lag = validate_int(lag, "lag", min_value=0)
    if lag < 1:
        raise ValueError(f"lag must be >= 1 to guarantee causality, got {lag}")
    expanding_weight = validate_float(
        expanding_weight, "expanding_weight", min_value=0.0, max_inclusive=1.0
    )
    ema_alpha = validate_float(ema_alpha, "ema_alpha", min_exclusive=0.0, max_inclusive=1.0)
    rolling_window = validate_int(rolling_window, "rolling_window", min_value=2)
    min_periods = validate_int(min_periods, "min_periods", min_value=2)

    n_cols = ic_frame.shape[1]
    min_weight = validate_float(min_weight, "min_weight", min_value=0.0, max_inclusive=1.0)
    max_weight = validate_float(max_weight, "max_weight", min_exclusive=0.0, max_inclusive=1.0)
    if min_weight > max_weight:
        raise ValueError("Invalid min_weight / max_weight bounds: min_weight > max_weight")
    if min_weight * n_cols > 1.0 + 1e-9:
        raise ValueError(f"min_weight ({min_weight}) * n_cols ({n_cols}) exceeds 1.0")
    if max_weight * n_cols < 1.0 - 1e-9:
        raise ValueError(f"max_weight ({max_weight}) * n_cols ({n_cols}) is below 1.0")

    ic_sorted = validate_and_sort_time_series(ic_frame, "ic_frame")
    vals = ic_sorted.to_numpy(dtype=np.float64, copy=False)
    n_rows = vals.shape[0]
    w_out = np.empty((n_rows, n_cols), dtype=np.float64)
    prev_w = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)

    for t in range(n_rows):
        end = t - lag + 1
        if end < min_periods:
            w_out[t] = prev_w
            continue

        hist = vals[:end]
        raw_ir = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col_h = hist[:, j]
            col_h = col_h[np.isfinite(col_h)]
            if col_h.size < min_periods:
                raw_ir[j] = 0.0
                continue
            sd_exp = float(col_h.std(ddof=1))
            ir_exp = float(col_h.mean()) / (sd_exp + 1e-8)
            sub_r = col_h[-rolling_window:] if col_h.size >= rolling_window else col_h
            if sub_r.size >= min(4, min_periods):
                sd_r = float(sub_r.std(ddof=1))
                ir_rol = float(sub_r.mean()) / (sd_r + 1e-8)
            else:
                ir_rol = ir_exp
            shrunk = expanding_weight * ir_exp + (1.0 - expanding_weight) * ir_rol
            raw_ir[j] = max(shrunk, 0.0)

        ir_sum = float(raw_ir.sum())
        if ir_sum <= 1e-12:
            target = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)
        else:
            target = raw_ir / ir_sum

        lo_tau = float(np.min(target)) - max_weight
        hi_tau = float(np.max(target)) - min_weight
        for _ in range(64):
            mid_tau = 0.5 * (lo_tau + hi_tau)
            if float(np.clip(target - mid_tau, min_weight, max_weight).sum()) > 1.0:
                lo_tau = mid_tau
            else:
                hi_tau = mid_tau
        target = np.clip(target - 0.5 * (lo_tau + hi_tau), min_weight, max_weight)

        cur_w = (1.0 - ema_alpha) * prev_w + ema_alpha * target
        cur_w = cur_w / float(cur_w.sum())
        w_out[t] = cur_w
        prev_w = cur_w

    return pd.DataFrame(w_out, index=ic_sorted.index, columns=ic_sorted.columns)


def cluster_capped_weights(
    factor_weights: dict[str, float],
    cluster_map: dict[str, str],
    *,
    max_cluster_weight: float = 0.35,
) -> ClusterWeightResult:
    """Project non-negative factor weights onto the simplex with hard cluster caps."""
    if not factor_weights:
        raise ValueError("factor_weights must be non-empty")
    max_cluster_weight = validate_float(
        max_cluster_weight, "max_cluster_weight", min_exclusive=0.0, max_inclusive=1.0
    )

    missing = [f for f in factor_weights if f not in cluster_map]
    if missing:
        raise ValueError(f"Factors missing from cluster_map: {missing}")

    raw: dict[str, float] = {}
    for k, v in factor_weights.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(
            v, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"factor_weights[{k!r}] must be a real number, got {type(v).__name__}.")
        fv = float(v)
        if not np.isfinite(fv) or fv < 0.0:
            raise ValueError(f"factor_weights[{k!r}] must be finite and non-negative, got {v!r}")
        raw[k] = fv
    total = sum(raw.values())
    if total <= 1e-12:
        n = len(raw)
        raw = dict.fromkeys(raw, 1.0 / n)
    else:
        raw = {k: v / total for k, v in raw.items()}

    clusters: dict[str, list[str]] = {}
    for f, c in cluster_map.items():
        if f in raw:
            clusters.setdefault(c, []).append(f)

    n_clusters = len(clusters)
    if n_clusters * max_cluster_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible cap: {n_clusters} clusters * max_cluster_weight="
            f"{max_cluster_weight:.4f} < 1.0"
        )

    c_weights = {c: sum(raw[f] for f in members) for c, members in clusters.items()}
    capped: set[str] = set()

    for _ in range(n_clusters + 2):
        over = [
            c for c, w in c_weights.items() if c not in capped and w > max_cluster_weight + 1e-12
        ]
        if not over:
            break
        for c in over:
            capped.add(c)
            c_weights[c] = max_cluster_weight
        remaining_budget = 1.0 - sum(c_weights[c] for c in capped)
        uncapped = [c for c in c_weights if c not in capped]
        uncapped_sum = sum(c_weights[c] for c in uncapped)
        if uncapped_sum > 1e-12:
            for c in uncapped:
                c_weights[c] = c_weights[c] / uncapped_sum * remaining_budget
        elif uncapped:
            for c in uncapped:
                c_weights[c] = remaining_budget / len(uncapped)

    out_weights: dict[str, float] = {}
    for c, members in clusters.items():
        member_sum = sum(raw[f] for f in members)
        if member_sum > 1e-12:
            for f in members:
                out_weights[f] = c_weights[c] * (raw[f] / member_sum)
        else:
            for f in members:
                out_weights[f] = c_weights[c] / len(members)

    return ClusterWeightResult(
        factor_weights=out_weights,
        cluster_weights=c_weights,
        capped_clusters=tuple(sorted(capped)),
        max_cluster_weight=max_cluster_weight,
    )


def compute_correlation_penalty(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.35,
    max_penalty: float = 0.75,
    active_ids: Sequence[str] | None = None,
) -> pd.Series:
    """Compute deterministic redundancy discount multipliers in ``[1 - max_penalty, 1.0]``."""
    if not (0.0 <= threshold < 1.0):
        raise ValueError(f"threshold must be in [0, 1), got {threshold}")
    if not (0.0 <= max_penalty < 1.0):
        raise ValueError(f"max_penalty must be in [0, 1), got {max_penalty}")

    if corr_matrix is None or corr_matrix.empty:
        return pd.Series(dtype=np.float64)

    cols = [str(c) for c in corr_matrix.columns]
    if active_ids is not None:
        keep = list(dict.fromkeys(str(c) for c in active_ids if str(c) in cols))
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


def apply_crowding_discount(
    weights: pd.Series,
    crowding_pct: pd.Series | None,
    discount_start_pct: float = 0.80,
    max_discount: float = 0.35,
) -> pd.Series:
    """Apply smooth piecewise-linear crowding discount to factor weights."""
    w = weights.astype(np.float64).copy()
    if w.empty or crowding_pct is None or crowding_pct.empty:
        return w
    if not (0.0 <= discount_start_pct < 1.0):
        raise ValueError(f"discount_start_pct must be in [0, 1), got {discount_start_pct}")
    if not (0.0 <= max_discount < 1.0):
        raise ValueError(f"max_discount must be in [0, 1), got {max_discount}")

    c_pct = crowding_pct.reindex(w.index).fillna(0.5).clip(0.0, 1.0)
    excess = ((c_pct - discount_start_pct) / (1.0 - discount_start_pct)).clip(0.0, 1.0)
    multipliers = 1.0 - max_discount * excess

    orig_sum = float(w.sum())
    discounted = w * multipliers
    new_sum = float(discounted.sum())
    if orig_sum > 1e-12 and new_sum > 1e-12:
        discounted = discounted * (orig_sum / new_sum)
    return discounted.astype(np.float64)


__all__ = [
    "ClusterWeightResult",
    "apply_crowding_discount",
    "cluster_capped_weights",
    "compute_correlation_penalty",
    "shrunk_ir_weights",
]
