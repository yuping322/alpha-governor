"""Regression tests for PR #1 delegation fidelity and API-boundary hardening."""

from __future__ import annotations

import math
import pathlib
import re

import numpy as np
import pandas as pd

from alpha_governor.evaluation.admission import (
    _deterministic_circular_shift_placebo,
    estimate_signal_half_life,
)
from alpha_governor.evaluation.clustering import compute_cross_sectional_corr
from alpha_governor.evaluation.v10_admission import (
    detect_zero_inflation,
    fast_circular_shift_placebo,
    fast_cs_block_placebo,
)


def test_zero_private_factor_evaluation_imports() -> None:
    """alpha-governor must only depend on public factor_evaluation APIs."""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    bad = [
        str(p)
        for p in src_root.rglob("*.py")
        if re.search(r"factor_evaluation\._", p.read_text())
    ]
    assert not bad, f"Private factor_evaluation imports found: {bad}"


def test_single_column_cross_sectional_corr_is_one() -> None:
    """Single-column super_df must return 1.0 on the diagonal, not NaN."""
    rng = np.random.default_rng(1)
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=5, freq="B"), ["A", "B", "C", "D"]],
        names=["date", "asset"],
    )
    sdf = pd.DataFrame({"f1": rng.normal(size=len(idx))}, index=idx)
    corr = compute_cross_sectional_corr(sdf)
    assert corr.loc["f1", "f1"] == 1.0


def test_estimate_signal_half_life_sanitizes_inf_and_enforces_min_cs() -> None:
    """estimate_signal_half_life must not crash on +/-inf and must require >= 5 valid assets."""
    rng = np.random.default_rng(2)
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=6, freq="B"), ["A", "B", "C", "D", "E", "F"]],
        names=["date", "asset"],
    )
    s = pd.Series(rng.normal(size=len(idx)), index=idx)
    s.iloc[0] = math.inf
    s.iloc[1] = -math.inf
    hl = estimate_signal_half_life(s)
    assert math.isfinite(hl) and hl >= 0.0

    # Cross-section of only 3 assets (< 5) should yield 0.0
    idx_small = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=6, freq="B"), ["A", "B", "C"]],
        names=["date", "asset"],
    )
    s_small = pd.Series(np.tile([1.0, 2.0, 3.0], 6), index=idx_small)
    assert estimate_signal_half_life(s_small) == 0.0


def test_v10_detect_zero_inflation_uses_pooled_fraction() -> None:
    """detect_zero_inflation must compute pooled finite zero fraction, not unweighted daily mean."""
    z_df = pd.DataFrame(
        [
            [0.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        ],
        index=pd.date_range("2024-01-01", periods=2, freq="B"),
    )
    assert abs(detect_zero_inflation(z_df) - (1.0 / 11.0)) < 1e-12


def test_placebo_delegations_honor_obs_abs_ic() -> None:
    """All delegated shift placebos must honor caller-provided obs_abs_ic."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    cols = [f"S{i}" for i in range(10)]
    fac = pd.DataFrame(rng.normal(size=(30, 10)), index=dates, columns=cols)
    fwd = pd.DataFrame(rng.normal(size=(30, 10)), index=dates, columns=cols)

    p_hi = fast_circular_shift_placebo(fac, fwd, obs_abs_ic=0.99, min_obs=5, n_shifts=10)
    p_lo = fast_circular_shift_placebo(fac, fwd, obs_abs_ic=0.0001, min_obs=5, n_shifts=10)
    assert p_hi < p_lo

    cs_hi = fast_cs_block_placebo(fac, fwd, obs_abs_ic=0.99, min_obs=5, n_shifts=8)
    cs_lo = fast_cs_block_placebo(fac, fwd, obs_abs_ic=0.0001, min_obs=5, n_shifts=8)
    assert cs_hi < cs_lo

    fac_s = fac.stack()
    fwd_s = fwd.stack()
    fac_s.index.names = ["date", "asset"]
    fwd_s.index.names = ["date", "asset"]
    d_hi = _deterministic_circular_shift_placebo(fac_s, fwd_s, obs_abs_ic=0.99, n_shifts=10)
    d_lo = _deterministic_circular_shift_placebo(fac_s, fwd_s, obs_abs_ic=0.0001, n_shifts=10)
    assert d_hi < d_lo


def test_compute_correlation_penalty_deduplicates_active_ids() -> None:
    """Duplicate entries in active_ids must not self-penalize or double-count redundancy."""
    from alpha_governor.allocator.weights import compute_correlation_penalty

    corr = pd.DataFrame([[1.0, 0.8], [0.8, 1.0]], index=["a", "b"], columns=["a", "b"])
    p_clean = compute_correlation_penalty(corr, active_ids=["a", "b"])
    p_dup = compute_correlation_penalty(corr, active_ids=["a", "a", "b"])
    assert p_clean.equals(p_dup)
