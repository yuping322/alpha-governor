"""Factor sleeve allocation helpers migrated from factor-evaluation and evaluation layers.

Contains pure portfolio-construction / weight-allocation rules that belong in the
governor allocator (not in the stateless factor-evaluation library):
- ``shrunk_ir_weights``: strictly causal Empirical-Bayes shrunk-IR sleeve weights
- ``cluster_capped_weights``: simplex projection with hard cluster weight ceilings
- ``compute_correlation_penalty``: smooth intra-cluster redundancy penalty multipliers
- ``apply_crowding_discount``: piecewise-linear PIT crowding weight discounts
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._validation import reject_bool_numeric, validate_datetime_index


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
    validate_datetime_index(idx, name)
    if isinstance(obj, pd.DataFrame):
        if not obj.columns.is_unique:
            raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")
        for col, dtype in zip(obj.columns, obj.dtypes, strict=True):
            _validate_real_numeric_dtype(dtype, f"{name}[{col!r}]")
        arr_check = obj.to_numpy(dtype=np.float64, copy=False)
    else:
        _validate_real_numeric_dtype(obj.dtype, name)
        arr_check = obj.to_numpy(dtype=np.float64, copy=False)
    if arr_check.size > 0 and np.isinf(arr_check).any():
        raise ValueError(f"Parameter '{name}' must not contain infinite (+/-inf) values.")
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


def _project_box_simplex(vec: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Project a 1D array onto {w : lo <= w_i <= hi, sum(w) == 1.0} without violating bounds."""
    n = vec.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if lo * n >= 1.0 - 1e-12 or hi * n <= 1.0 + 1e-12:
        return np.clip(np.full(n, 1.0 / float(n), dtype=np.float64), lo, hi)
    lo_tau = float(np.min(vec)) - hi
    hi_tau = float(np.max(vec)) - lo
    for _ in range(80):
        mid_tau = 0.5 * (lo_tau + hi_tau)
        if float(np.clip(vec - mid_tau, lo, hi).sum()) > 1.0:
            lo_tau = mid_tau
        else:
            hi_tau = mid_tau
    w = np.clip(vec - 0.5 * (lo_tau + hi_tau), lo, hi)
    diff = 1.0 - float(w.sum())
    if diff > 1e-15:
        headroom = hi - w
        hr_sum = float(headroom.sum())
        if hr_sum > 1e-15:
            w = np.clip(w + min(diff, hr_sum) * (headroom / hr_sum), lo, hi)
    elif diff < -1e-15:
        slack = w - lo
        sl_sum = float(slack.sum())
        if sl_sum > 1e-15:
            w = np.clip(w - min(-diff, sl_sum) * (slack / sl_sum), lo, hi)
    return w


def _safe_ir_ratio(arr: np.ndarray, eps: float = 1e-8, ddof: int = 1) -> float:
    """Compute mean(arr) / (std(arr, ddof=ddof) + eps) without float64 overflow."""
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 1e100:
        scaled = arr / max_abs
        sd = float(scaled.std(ddof=ddof))
        return float(scaled.mean()) / (sd + eps / max_abs)
    sd = float(arr.std(ddof=ddof))
    return float(arr.mean()) / (sd + eps)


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
    if min_weight * n_cols > 1.0 + 1e-12:
        raise ValueError(f"min_weight ({min_weight}) * n_cols ({n_cols}) exceeds 1.0")
    if max_weight * n_cols < 1.0 - 1e-12:
        raise ValueError(f"max_weight ({max_weight}) * n_cols ({n_cols}) is below 1.0")

    ic_sorted = validate_and_sort_time_series(ic_frame, "ic_frame")
    vals = ic_sorted.to_numpy(dtype=np.float64, copy=False)
    n_rows = vals.shape[0]
    w_out = np.empty((n_rows, n_cols), dtype=np.float64)
    prev_w = np.clip(np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64), min_weight, max_weight)
    warned_fallback = False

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
            ir_exp = _safe_ir_ratio(col_h, eps=1e-8, ddof=1)
            sub_r = col_h[-rolling_window:] if col_h.size >= rolling_window else col_h
            if sub_r.size >= min(4, min_periods):
                ir_rol = _safe_ir_ratio(sub_r, eps=1e-8, ddof=1)
            else:
                ir_rol = ir_exp
            shrunk = expanding_weight * ir_exp + (1.0 - expanding_weight) * ir_rol
            raw_ir[j] = max(shrunk, 0.0)

        ir_sum = float(raw_ir.sum())
        if ir_sum <= 1e-12:
            if not warned_fallback:
                warnings.warn(
                    "shrunk_ir_weights: all shrunk IRs are <= 0; falling back to equal target weights",
                    UserWarning,
                    stacklevel=2,
                )
                warned_fallback = True
            target = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)
        else:
            target = raw_ir / ir_sum

        target = _project_box_simplex(target, min_weight, max_weight)

        cur_w = (1.0 - ema_alpha) * prev_w + ema_alpha * target
        cur_w = _project_box_simplex(cur_w, min_weight, max_weight)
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
    max_raw = max(raw.values())
    if max_raw > 1e100:
        raw = {k: v / max_raw for k, v in raw.items()}
    total = sum(raw.values())
    if not math.isfinite(total) or total <= 1e-12:
        warnings.warn(
            "cluster_capped_weights: total input weight <= 1e-12; falling back to equal weights before capping",
            UserWarning,
            stacklevel=2,
        )
        n = len(raw)
        raw = dict.fromkeys(raw, 1.0 / n)
    else:
        raw = {k: v / total for k, v in raw.items()}

    clusters: dict[str, list[str]] = {}
    for f in sorted(raw.keys()):
        c = cluster_map[f]
        if c is None or (not isinstance(c, str) and bool(pd.isna(c))) or not str(c).strip():
            cid = "C_UNCLUSTERED"
        else:
            cid = str(c).strip()
        clusters.setdefault(cid, []).append(f)

    n_clusters = len(clusters)
    if n_clusters * max_cluster_weight < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible cap: {n_clusters} clusters * max_cluster_weight="
            f"{max_cluster_weight:.4f} < 1.0"
        )

    c_weights = {c: sum(raw[f] for f in members) for c, members in clusters.items()}
    capped: set[str] = set()

    for _ in range(n_clusters + 2):
        over = [
            c for c, w in c_weights.items() if c not in capped and w > max_cluster_weight + 1e-15
        ]
        if not over:
            break
        for c in over:
            capped.add(c)
            c_weights[c] = max_cluster_weight
        remaining_budget = max(0.0, 1.0 - sum(c_weights[c] for c in capped))
        uncapped = [c for c in c_weights if c not in capped]
        uncapped_sum = sum(c_weights[c] for c in uncapped)
        if uncapped_sum > 1e-12:
            for c in uncapped:
                c_weights[c] = c_weights[c] / uncapped_sum * remaining_budget
        elif uncapped:
            for c in uncapped:
                c_weights[c] = remaining_budget / len(uncapped)

    for c, cw in c_weights.items():
        c_weights[c] = min(max(cw, 0.0), max_cluster_weight)

    out_weights: dict[str, float] = {}
    for c, members in clusters.items():
        member_sum = sum(raw[f] for f in members)
        if member_sum > 1e-12:
            for f in members:
                out_weights[f] = c_weights[c] * (raw[f] / member_sum)
        else:
            for f in members:
                out_weights[f] = c_weights[c] / len(members)
        grp_tot = sum(out_weights[f] for f in members)
        if grp_tot > max_cluster_weight and grp_tot > 0.0:
            scale = max_cluster_weight / grp_tot
            for f in members:
                out_weights[f] *= scale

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
    threshold = validate_float(threshold, "threshold", min_value=0.0, max_exclusive=1.0)
    max_penalty = validate_float(max_penalty, "max_penalty", min_value=0.0, max_exclusive=1.0)

    if corr_matrix is None or corr_matrix.empty:
        return pd.Series(dtype=np.float64)
    validate_unique_axes(corr_matrix, "corr_matrix")
    reject_bool_numeric(corr_matrix, "corr_matrix")

    corr_aligned = corr_matrix.copy()
    corr_aligned.index = corr_aligned.index.astype(str)
    corr_aligned.columns = corr_aligned.columns.astype(str)
    if corr_aligned.index.has_duplicates or corr_aligned.columns.has_duplicates:
        raise ValueError("corr_matrix contains duplicate labels after string conversion.")
    idx_set = set(corr_aligned.index)
    col_set = set(corr_aligned.columns)
    if active_ids is not None:
        keep = list(dict.fromkeys(str(c) for c in active_ids if str(c) in col_set and str(c) in idx_set))
        if not keep:
            return pd.Series(dtype=np.float64)
        sub = corr_aligned.loc[keep, keep]
    else:
        if idx_set != col_set:
            raise ValueError("corr_matrix must be square with matching index and column labels.")
        cols_order = list(corr_aligned.columns)
        sub = corr_aligned.loc[cols_order, cols_order]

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
    discount_start_pct = validate_float(
        discount_start_pct, "discount_start_pct", min_value=0.0, max_exclusive=1.0
    )
    max_discount = validate_float(
        max_discount, "max_discount", min_value=0.0, max_exclusive=1.0
    )
    reject_bool_numeric(weights, "weights")
    if crowding_pct is not None:
        reject_bool_numeric(crowding_pct, "crowding_pct")
    if weights.index.astype(str).has_duplicates:
        raise ValueError("weights contains duplicate factor labels")
    if crowding_pct is not None and crowding_pct.index.astype(str).has_duplicates:
        raise ValueError("crowding_pct contains duplicate factor labels")
    w = weights.astype(np.float64).copy()
    if w.empty or crowding_pct is None or crowding_pct.empty:
        return w

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
    c_pct = (
        crowding_pct.reindex(w.index)
        .astype(np.float64)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.5)
        .clip(0.0, 1.0)
    )
    excess = ((c_pct - discount_start_pct) / (1.0 - discount_start_pct)).clip(0.0, 1.0)
    multipliers = 1.0 - max_discount * excess

    max_w = float(w.max()) if len(w) > 0 else 0.0
    if max_w > 1e100:
        w_scaled = w / max_w
        orig_sum = float(w_scaled.sum())
        discounted_scaled = w_scaled * multipliers
        new_sum = float(discounted_scaled.sum())
        if math.isfinite(orig_sum) and math.isfinite(new_sum) and orig_sum > 1e-12 and new_sum > 1e-12:
            discounted = (discounted_scaled * (orig_sum / new_sum)) * max_w
        else:
            discounted = w * multipliers
    else:
        orig_sum = float(w.sum())
        discounted = w * multipliers
        new_sum = float(discounted.sum())
        if math.isfinite(orig_sum) and math.isfinite(new_sum) and orig_sum > 1e-12 and new_sum > 1e-12:
            discounted = discounted * (orig_sum / new_sum)
    return discounted.astype(np.float64)


def resolve_family_map(
    factor_ids: Sequence[str],
    registry_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    family_overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map string factor IDs to family/track names using registry metadata."""
    fam_map: dict[str, str] = {}
    for fid in factor_ids:
        sid = str(fid)
        if family_overrides and sid in family_overrides:
            fam_map[sid] = str(family_overrides[sid])
        elif registry_metadata and sid in registry_metadata:
            track = registry_metadata[sid].get("track") or registry_metadata[sid].get("family") or sid
            fam_map[sid] = str(track)
        else:
            fam_map[sid] = sid
    return fam_map


def compute_shrunk_ir(mat: np.ndarray, shrinkage_k: float = 12.0) -> np.ndarray:
    """Compute sample-size shrunk IR per factor (shape: ``(F, T_obs)``)."""
    shrinkage_k = validate_float(shrinkage_k, "shrinkage_k", min_value=0.0)
    reject_bool_numeric(mat, "mat")
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"mat must be 2-dimensional (F, T_obs); got shape {arr.shape}")
    n_factors = arr.shape[0]
    ir = np.zeros(n_factors, dtype=np.float64)
    for f in range(n_factors):
        v = arr[f]
        m = np.isfinite(v)
        cnt = int(m.sum())
        if cnt >= 6:
            ratio = _safe_ir_ratio(v[m], eps=1e-6, ddof=0)
            shrink = math.sqrt(cnt / (cnt + shrinkage_k))
            ir[f] = ratio * shrink
    return ir


def build_static9_invvol_ir_weights(
    ir_values: Mapping[str, float],
    vol_values: Mapping[str, float],
    min_ir_floor: float = 0.0,
    max_single_weight: float = 0.30,
) -> dict[str, float]:
    """Deterministic zero-seed Static-9 ``InvVol x IR`` factor weighting rule."""
    min_ir_floor = validate_float(min_ir_floor, "min_ir_floor")
    max_single_weight = validate_float(
        max_single_weight, "max_single_weight", min_exclusive=0.0, max_inclusive=1.0
    )
    ids = sorted(ir_values.keys())
    if not ids:
        return {}
    raw = np.zeros(len(ids), dtype=np.float64)
    for i, fid in enumerate(ids):
        ir_entry = ir_values.get(fid, 0.0)
        vol_entry = vol_values.get(fid, 1.0)
        raw_ir_v = 0.0 if (ir_entry is None or isinstance(ir_entry, (bool, np.bool_))) else float(ir_entry)
        raw_vol_v = 1.0 if (vol_entry is None or isinstance(vol_entry, (bool, np.bool_))) else float(vol_entry)
        ir_v = max(raw_ir_v if math.isfinite(raw_ir_v) else 0.0, min_ir_floor)
        vol_v = max(raw_vol_v if (math.isfinite(raw_vol_v) and raw_vol_v > 0.0) else 1.0, 1e-6)
        raw[i] = max(0.0, ir_v / vol_v)
    if raw.sum() <= 1e-12:
        raw = np.ones(len(ids), dtype=np.float64)
    raw /= raw.sum()
    eff_cap = max(max_single_weight, 1.0 / len(ids))
    raw = _project_box_simplex(raw, 0.0, eff_cap)
    return {fid: float(raw[i]) for i, fid in enumerate(ids)}


def _waterfill_capped(
    values: np.ndarray,
    caps: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Exact proportional water-filling of non-negative values onto sum == target_sum with w_i <= caps_i."""
    n = values.size
    if n == 0 or target_sum <= 1e-15:
        return np.zeros(n, dtype=np.float64)
    w = np.maximum(values.astype(np.float64, copy=True), 0.0)
    s = float(w.sum())
    if s <= 1e-15:
        cap_sum = float(caps.sum())
        if cap_sum <= 1e-15:
            return np.zeros(n, dtype=np.float64)
        w = target_sum * (caps / cap_sum)
    else:
        w *= target_sum / s

    capped = np.zeros(n, dtype=bool)
    for _ in range(n + 2):
        over = (~capped) & (w > caps + 1e-15)
        if not np.any(over):
            break
        capped |= over
        w[capped] = caps[capped]
        rem = max(0.0, target_sum - float(w[capped].sum()))
        uncapped = ~capped
        if not np.any(uncapped):
            break
        u_sum = float(w[uncapped].sum())
        if u_sum > 1e-15:
            w[uncapped] *= rem / u_sum
        else:
            u_cap = float(caps[uncapped].sum())
            if u_cap > 1e-15:
                w[uncapped] = rem * (caps[uncapped] / u_cap)
            else:
                w[uncapped] = 0.0

    w = np.minimum(np.maximum(w, 0.0), caps)
    return w


def _enforce_simplex_caps(
    w: np.ndarray,
    active_mask: np.ndarray,
    f2fam: np.ndarray,
    n_fam: int,
    factor_cap: float,
    family_cap: float,
) -> np.ndarray:
    """Enforce single-factor and family caps on the simplex over active factors.

    Uses exact two-level tree water-filling (Level 1: family caps
    ``min(family_cap, n_c * factor_cap)``, Level 2: intra-family ``factor_cap``)
    so feasible caps are never breached by oscillation or post-loop renormalization.
    """
    active_bool = np.asarray(active_mask, dtype=bool)
    active_idx = np.flatnonzero(active_bool)
    out = np.zeros(active_bool.size, dtype=np.float64)
    if active_idx.size == 0:
        return out

    w_clean = np.where(active_bool & np.isfinite(w), np.maximum(w, 0.0), 0.0).astype(np.float64)
    max_w = float(np.max(w_clean)) if w_clean.size > 0 else 0.0
    if max_w > 1e100:
        w_clean = w_clean / max_w
    total = float(w_clean.sum())
    if not math.isfinite(total) or total <= 1e-12:
        w_clean[active_idx] = 1.0 / float(active_idx.size)
    else:
        w_clean /= total

    fam_members: list[np.ndarray] = []
    for fam_idx in range(n_fam):
        members = np.flatnonzero((f2fam == fam_idx) & active_bool)
        if members.size > 0:
            fam_members.append(members)
    if not fam_members:
        return out

    fam_counts = np.array([m.size for m in fam_members], dtype=np.float64)
    eff_factor_cap = float(factor_cap)
    eff_family_cap = float(family_cap)
    fam_caps = np.minimum(eff_family_cap, fam_counts * eff_factor_cap)

    if float(fam_caps.sum()) < 1.0 - 1e-12:
        # Infeasible simplex (e.g., too few active factors/families for hard caps):
        # minimally relax caps so full simplex exposure sums to 1.0 deterministically.
        warnings.warn(
            f"_enforce_simplex_caps: infeasible caps on active subset "
            f"(max_capacity={float(fam_caps.sum()):.6f} < 1.0 for factor_cap={eff_factor_cap:.4f}, "
            f"family_cap={eff_family_cap:.4f}); relaxing caps minimally",
            UserWarning,
            stacklevel=2,
        )
        eff_factor_cap = max(eff_factor_cap, 1.0 / float(active_idx.size))
        fam_caps = np.minimum(eff_family_cap, fam_counts * eff_factor_cap)
        if float(fam_caps.sum()) < 1.0 - 1e-12:
            lo_fc, hi_fc = eff_family_cap, 1.0
            for _ in range(64):
                mid_fc = 0.5 * (lo_fc + hi_fc)
                if float(np.minimum(mid_fc, fam_counts * eff_factor_cap).sum()) < 1.0:
                    lo_fc = mid_fc
                else:
                    hi_fc = mid_fc
            eff_family_cap = hi_fc
            fam_caps = np.minimum(eff_family_cap, fam_counts * eff_factor_cap)

    fam_raw = np.array([float(w_clean[m].sum()) for m in fam_members], dtype=np.float64)
    fam_target = _waterfill_capped(fam_raw, fam_caps, target_sum=1.0)

    for m, f_tot in zip(fam_members, fam_target, strict=True):
        mem_caps = np.full(m.size, eff_factor_cap, dtype=np.float64)
        out[m] = _waterfill_capped(w_clean[m], mem_caps, target_sum=float(f_tot))

    return out


def project_capped_weights(
    raw_ir: pd.Series,
    family_map: Mapping[str, str],
    factor_cap: float = 0.15,
    family_cap: float = 0.30,
    threshold: float = 0.05,
    active_ids: Sequence[str] | None = None,
    corr_penalty: pd.Series | None = None,
) -> pd.Series:
    """Project shrunk IR onto the simplex with single-factor, family, and correlation penalties."""
    factor_cap = validate_float(factor_cap, "factor_cap", min_exclusive=0.0, max_inclusive=1.0)
    family_cap = validate_float(family_cap, "family_cap", min_exclusive=0.0, max_inclusive=1.0)
    threshold = validate_float(threshold, "threshold")
    reject_bool_numeric(raw_ir, "raw_ir")
    if corr_penalty is not None:
        reject_bool_numeric(corr_penalty, "corr_penalty")
    if raw_ir.index.astype(str).has_duplicates:
        raise ValueError("raw_ir contains duplicate factor labels")
    if corr_penalty is not None and corr_penalty.index.astype(str).has_duplicates:
        raise ValueError("corr_penalty contains duplicate factor labels")
    ids = [str(k) for k in raw_ir.index]
    n_factors = len(ids)
    if n_factors == 0:
        return pd.Series(dtype=np.float64)

    active_set = {str(k) for k in active_ids} if active_ids is not None else set(ids)
    active_mask = np.array([fid in active_set for fid in ids], dtype=bool)
    if not np.any(active_mask):
        return pd.Series(0.0, index=ids, dtype=np.float64)

    ir_arr = np.where(np.isfinite(raw_ir.to_numpy(dtype=np.float64)), raw_ir.to_numpy(dtype=np.float64), 0.0)
    w = np.where(active_mask, np.maximum(ir_arr - threshold, 0.0), 0.0)
    if int(np.sum(w > 0)) < min(5, int(active_mask.sum())):
        w = np.where(active_mask, np.maximum(ir_arr, 0.0), 0.0)

    if corr_penalty is not None and not corr_penalty.empty:
        pen_s = corr_penalty.copy()
        pen_s.index = pen_s.index.astype(str)
        pen = np.array([float(pen_s.get(fid, 1.0)) for fid in ids], dtype=np.float64)
        pen = np.where(np.isfinite(pen), np.clip(pen, 0.05, 1.0), 1.0)
        w = w * pen

    max_w = float(np.max(w)) if w.size > 0 else 0.0
    if max_w > 1e100:
        w = w / max_w
    w_sum = float(w.sum())
    if not math.isfinite(w_sum) or w_sum <= 1e-12:
        warnings.warn(
            "project_capped_weights: no positive shrunk IR among active factors; "
            "falling back to capped equal weights",
            UserWarning,
            stacklevel=2,
        )
        w = active_mask.astype(np.float64)
        w /= max(float(w.sum()), 1.0)
    else:
        w /= w_sum
    fam_labels = sorted({str(family_map.get(fid, fid)) for fid in ids})
    fam_to_int = {lbl: idx for idx, lbl in enumerate(fam_labels)}
    f2fam = np.array([fam_to_int[str(family_map.get(fid, fid))] for fid in ids], dtype=np.int32)
    n_fam = len(fam_labels)

    min_needed = int(np.ceil(1.0 / max(factor_cap, 1e-6)))
    if int(active_mask.sum()) >= min_needed and int(np.sum(w > 0)) < min_needed:
        floor = active_mask.astype(np.float64)
        floor /= max(float(floor.sum()), 1.0)
        w = 0.70 * w + 0.30 * floor

    w = _enforce_simplex_caps(w, active_mask, f2fam, n_fam, factor_cap, family_cap)
    return pd.Series(w, index=ids, dtype=np.float64)



__all__ = [
    "ClusterWeightResult",
    "EndogenousWeightConfig",
    "_enforce_simplex_caps",
    "apply_crowding_discount",
    "build_static9_invvol_ir_weights",
    "cluster_capped_weights",
    "compute_correlation_penalty",
    "compute_endogenous_weights",
    "compute_shrunk_ir",
    "project_capped_weights",
    "resolve_family_map",
    "shrunk_ir_weights",
]


@dataclass(frozen=True)
class EndogenousWeightConfig:
    """Configuration for v11.1 endogenous factor weighting formula.

    Formula:
        w_raw = w_base * clip(m_val * m_mom, alpha_min, alpha_max) * max(risk_floor, m_risk * m_dd)
    with asymmetric EMA smoothing (faster risk cut ``eta_down``, slower recovery ``eta_up``)
    and deadband suppression to eliminate noisy rebalance churn.
    """

    alpha_min: float = 0.60
    alpha_max: float = 1.40
    risk_floor: float = 0.15
    downside_vol_gamma: float = 0.50
    turnover_surge_start: float = 1.50
    turnover_surge_max_pen: float = 0.35
    dd_autocorr_shrink: float = 0.50
    dd_max_decay: float = 0.60
    eta_down: float = 0.50
    eta_up: float = 0.20
    deadband: float = 0.01

    def __post_init__(self) -> None:
        for fname in (
            "alpha_min",
            "alpha_max",
            "risk_floor",
            "downside_vol_gamma",
            "turnover_surge_start",
            "turnover_surge_max_pen",
            "dd_autocorr_shrink",
            "dd_max_decay",
            "eta_down",
            "eta_up",
            "deadband",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{fname} must be a finite number; got {val!r}")
        if not (0.0 < self.alpha_min <= self.alpha_max):
            raise ValueError(
                f"alpha_min/alpha_max must satisfy 0 < min <= max; got [{self.alpha_min}, {self.alpha_max}]"
            )
        if not (0.0 < self.risk_floor <= 1.0):
            raise ValueError(f"risk_floor must be in (0, 1]; got {self.risk_floor}")
        if self.downside_vol_gamma < 0.0:
            raise ValueError(f"downside_vol_gamma must be >= 0; got {self.downside_vol_gamma}")
        if self.turnover_surge_start <= 0.0:
            raise ValueError(f"turnover_surge_start must be > 0; got {self.turnover_surge_start}")
        if not (0.0 <= self.turnover_surge_max_pen <= 1.0):
            raise ValueError(f"turnover_surge_max_pen must be in [0, 1]; got {self.turnover_surge_max_pen}")
        if not (0.0 <= self.dd_autocorr_shrink <= 1.0):
            raise ValueError(f"dd_autocorr_shrink must be in [0, 1]; got {self.dd_autocorr_shrink}")
        if not (0.0 <= self.dd_max_decay <= 1.0):
            raise ValueError(f"dd_max_decay must be in [0, 1]; got {self.dd_max_decay}")
        if not (0.0 < self.eta_down <= 1.0) or not (0.0 < self.eta_up <= 1.0):
            raise ValueError(f"eta_down and eta_up must be in (0, 1]; got ({self.eta_down}, {self.eta_up})")
        if not (0.0 <= self.deadband <= 1.0):
            raise ValueError(f"deadband must be in [0, 1]; got {self.deadband}")


def compute_endogenous_weights(
    base_weights: Mapping[str, float],
    *,
    prev_weights: Mapping[str, float] | None = None,
    val_mult: Mapping[str, float] | None = None,
    mom_mult: Mapping[str, float] | None = None,
    downside_vol_ratio: Mapping[str, float] | None = None,
    turnover_surge_ratio: Mapping[str, float] | None = None,
    drawdown_z: Mapping[str, float] | None = None,
    lag1_autocorr: Mapping[str, float] | None = None,
    config: EndogenousWeightConfig | None = None,
) -> dict[str, float]:
    """Compute v11.1 endogenous factor weights with asymmetric EMA and deadband.

    Parameters
    ----------
    base_weights : Mapping[str, float]
        Positive prior weights per factor.
    prev_weights : Mapping[str, float], optional
        Previous rebalance weights for asymmetric EMA + deadband.
    val_mult : Mapping[str, float], optional
        Valuation/dispersion multiplier ``m_val`` (default 1.0).
    mom_mult : Mapping[str, float], optional
        Causal factor-momentum multiplier ``m_mom`` (default 1.0).
    downside_vol_ratio : Mapping[str, float], optional
        Ratio of trailing downside vol to long-run median (>1 scales down by ``ratio**(-gamma)``).
    turnover_surge_ratio : Mapping[str, float], optional
        Top-decile turnover surge ratio (> ``turnover_surge_start`` applies crowding discount).
    drawdown_z : Mapping[str, float], optional
        Positive drawdown severity z-score (>= 0).
    lag1_autocorr : Mapping[str, float], optional
        Causal lag-1 return autocorrelation; positive shrunk autocorr amplifies drawdown decay.
    """
    cfg = config or EndogenousWeightConfig()
    pos = {
        str(k): float(v)
        for k, v in base_weights.items()
        if v is not None and not isinstance(v, (bool, np.bool_)) and np.isfinite(float(v)) and float(v) > 0.0
    }
    if not pos:
        return {}
    max_pos = max(pos.values())
    if max_pos > 1e100:
        pos = {k: v / max_pos for k, v in pos.items()}

    def _safe_map_float(
        mapping: Mapping[str, float] | None,
        key: str,
        default: float,
        *,
        positive_only: bool = False,
    ) -> float:
        if not mapping or key not in mapping:
            return default
        raw_val = mapping[key]
        if raw_val is None or isinstance(raw_val, (bool, np.bool_)):
            return default
        fv = float(raw_val)
        if not np.isfinite(fv) or (positive_only and fv <= 0.0):
            return default
        return fv

    raw: dict[str, float] = {}
    for fid, w_base in pos.items():
        mv = _safe_map_float(val_mult, fid, 1.0, positive_only=True)
        mm = _safe_map_float(mom_mult, fid, 1.0, positive_only=True)
        alpha_mult = float(np.clip(mv * mm, cfg.alpha_min, cfg.alpha_max))

        # Causal downside-vol scaling (gamma = 0.5), log-clamped to avoid OverflowError
        dvr = _safe_map_float(downside_vol_ratio, fid, 1.0, positive_only=True)
        log_vol = max(-50.0, min(50.0, -cfg.downside_vol_gamma * math.log(dvr)))
        m_vol = float(np.clip(math.exp(log_vol), 0.35, 1.25))

        # Top-decile turnover surge crowding penalty
        tsr = _safe_map_float(turnover_surge_ratio, fid, 1.0)
        if tsr > cfg.turnover_surge_start:
            excess = min(1.0, (tsr - cfg.turnover_surge_start) / max(cfg.turnover_surge_start, 0.5))
            m_turn = 1.0 - cfg.turnover_surge_max_pen * excess
        else:
            m_turn = 1.0
        m_risk = m_vol * m_turn

        # Lag-1 shrunk autocorrelation drawdown decay
        dd = max(0.0, _safe_map_float(drawdown_z, fid, 0.0))
        ac = float(np.clip(_safe_map_float(lag1_autocorr, fid, 0.0), -1.0, 1.0))
        shrunk_pos_ac = max(0.0, ac * cfg.dd_autocorr_shrink)
        dd_decay = min(cfg.dd_max_decay, dd * (0.15 + 0.35 * shrunk_pos_ac))
        m_dd = max(0.20, 1.0 - dd_decay)

        risk_mult = max(cfg.risk_floor, m_risk * m_dd)
        raw[fid] = w_base * alpha_mult * risk_mult

    tot_raw = sum(raw.values())
    if tot_raw <= 1e-12:
        tot_b = sum(pos.values())
        target = {k: v / tot_b for k, v in pos.items()}
    else:
        target = {k: v / tot_raw for k, v in raw.items()}

    if not prev_weights:
        return target

    # Asymmetric EMA + deadband
    prev_clean: dict[str, float] = {}
    for k in target:
        raw_p = prev_weights.get(k, 0.0)
        if raw_p is not None and not isinstance(raw_p, (bool, np.bool_)) and np.isfinite(float(raw_p)) and float(raw_p) > 0.0:
            prev_clean[k] = float(raw_p)
        else:
            prev_clean[k] = 0.0
    max_prev = max(prev_clean.values()) if prev_clean else 0.0
    if max_prev > 1e100:
        prev_clean = {k: v / max_prev for k, v in prev_clean.items()}
    prev_sum = sum(prev_clean.values())
    if not math.isfinite(prev_sum) or prev_sum <= 1e-12:
        return target
    prev_norm = {k: v / prev_sum for k, v in prev_clean.items()}

    smoothed: dict[str, float] = {}
    for fid, tgt in target.items():
        prv = prev_norm[fid]
        if abs(tgt - prv) < cfg.deadband:
            smoothed[fid] = prv
        else:
            eta = cfg.eta_down if tgt < prv else cfg.eta_up
            smoothed[fid] = prv + eta * (tgt - prv)

    tot_s = sum(smoothed.values())
    if tot_s <= 1e-12:
        return target
    return {k: v / tot_s for k, v in smoothed.items()}
