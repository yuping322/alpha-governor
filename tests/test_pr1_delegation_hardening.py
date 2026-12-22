"""Regression tests for delegation fidelity, slimming redlines, and API boundaries."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd

from alpha_governor.allocator.weights import compute_correlation_penalty
from alpha_governor.evaluation.clustering import compute_cross_sectional_corr


def test_zero_private_factor_evaluation_imports() -> None:
    """alpha-governor must only depend on public factor_evaluation APIs."""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    bad = [
        str(p)
        for p in src_root.rglob("*.py")
        if re.search(r"factor_evaluation\._", p.read_text(encoding="utf-8"))
    ]
    assert not bad, f"Private factor_evaluation imports found: {bad}"


def test_no_duplicate_factor_admission_engines() -> None:
    """Offline factor admission must live solely in factor-evaluation, not alpha-governor."""
    pkg_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "alpha_governor"
    forbidden = [
        pkg_root / "evaluation" / "admission.py",
        pkg_root / "evaluation" / "v10_admission.py",
        pkg_root / "mining" / "factory.py",
        pkg_root / "reporting" / "manifest_bridge.py",
    ]
    still_present = [str(p) for p in forbidden if p.exists()]
    assert not still_present, f"Duplicate factor admission engines must stay removed: {still_present}"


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


def test_compute_correlation_penalty_deduplicates_active_ids() -> None:
    """Duplicate entries in active_ids must not self-penalize or double-count redundancy."""
    corr = pd.DataFrame([[1.0, 0.8], [0.8, 1.0]], index=["a", "b"], columns=["a", "b"])
    p_clean = compute_correlation_penalty(corr, active_ids=["a", "b"])
    p_dup = compute_correlation_penalty(corr, active_ids=["a", "a", "b"])
    assert p_clean.equals(p_dup)
