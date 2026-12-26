"""Shared scale-invariant numerical guards for alpha_governor."""

from __future__ import annotations

import math

import numpy as np

STD_TOL: float = 1e-15


def is_constant_1d(values: object) -> bool:
    """Return True if a 1D array-like has <2 finite values or is numerically constant.

    Uses the scale-invariant tolerance ``STD_TOL * max(1.0, |mean|)`` consistent
    with ``upstream evaluation``'s constant-input contract, preventing both:
    - false constant classification on small-scale non-constant signals (e.g. 1e-13),
    - noise amplification on large-magnitude constant signals (e.g. 1e10 + float jitter).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return True
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    if v_min == v_max:
        return True
    max_abs = max(abs(v_min), abs(v_max))
    if max_abs > 1e100:
        scaled = arr / max_abs
        mean_s = float(np.mean(scaled))
        pop_std_s = float(np.std(scaled, ddof=0))
        if not math.isfinite(pop_std_s):
            return False
        tol_s = STD_TOL * max(1.0 / max_abs, abs(mean_s))
        return pop_std_s <= tol_s
    mean = float(np.mean(arr))
    pop_std = float(np.std(arr, ddof=0))
    if not math.isfinite(pop_std):
        return False
    tol = STD_TOL * max(1.0, abs(mean))
    return pop_std <= tol
