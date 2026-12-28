"""Shared strict parameter validation and finite-value sanitization primitives."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter (explicitly rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool); got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}; got {value!r}")
    return value


def require_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: float | None = None,
    max_value: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    """Validate a finite real-numeric parameter (explicitly rejecting ``bool``, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number (not bool); got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {out!r}")
    if min_exclusive is not None and out <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive}; got {out!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}; got {out!r}")
    if max_exclusive is not None and out >= max_exclusive:
        raise ValueError(f"{name} must be < {max_exclusive}; got {out!r}")
    return out


def require_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean parameter."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {value!r}")
    return value


def require_non_empty_str(value: Any, name: str) -> str:
    """Validate a non-empty string parameter."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str; got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return value


def reject_bool_numeric(data: Any, name: str) -> None:
    """Reject boolean dtype (or object containers holding bools) for numeric arrays/Series/DataFrames."""
    if isinstance(data, pd.DataFrame):
        for i in range(data.shape[1]):
            col_series = data.iloc[:, i]
            if pd.api.types.is_bool_dtype(col_series) or (
                col_series.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in col_series)
            ):
                raise TypeError(f"{name} must be numeric, not bool (column {data.columns[i]!r})")
        return
    if isinstance(data, pd.Series):
        if pd.api.types.is_bool_dtype(data) or (
            data.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in data)
        ):
            raise TypeError(f"{name} must be numeric, not bool")
        return
    arr = np.asarray(data)
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in arr.flat)
    ):
        raise TypeError(f"{name} must be numeric, not bool")


def sanitize_finite_weights(
    weights: Mapping[str, float] | None,
    *,
    require_positive: bool = True,
) -> dict[str, float]:
    """Filter out ``bool``, ``NaN``, ``±Inf`` (and non-positive when requested)."""
    if not weights:
        return {}
    out: dict[str, float] = {}
    for k, v in weights.items():
        if v is None or isinstance(v, (bool, np.bool_)):
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        if require_positive and fv <= 0.0:
            continue
        out[str(k)] = fv
    return out


def require_unique_str_index(series: pd.Series, name: str) -> pd.Series:
    """Return a shallow copy with string index, raising ValueError on duplicate labels."""
    out = series.copy()
    str_idx = out.index.astype(str)
    if str_idx.has_duplicates:
        raise ValueError(f"{name} contains duplicate symbol labels")
    out.index = str_idx
    return out


__all__ = [
    "reject_bool_numeric",
    "require_bool",
    "require_float",
    "require_int",
    "require_non_empty_str",
    "require_unique_str_index",
    "sanitize_finite_weights",
]
