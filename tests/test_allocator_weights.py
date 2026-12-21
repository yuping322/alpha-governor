"""Unit and property tests for alpha_governor.allocator.weights."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from alpha_governor.allocator.weights import (
    apply_crowding_discount,
    cluster_capped_weights,
    compute_correlation_penalty,
    shrunk_ir_weights,
)


def test_shrunk_ir_weights_causality_and_bounds() -> None:
    dates = pd.date_range("2020-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(7)
    ic_df = pd.DataFrame(
        {
            "strong": rng.normal(0.10, 0.05, size=36),
            "medium": rng.normal(0.05, 0.06, size=36),
            "weak": rng.normal(-0.02, 0.05, size=36),
            "steady": rng.normal(0.07, 0.04, size=36),
        },
        index=dates,
    )
    with pytest.raises(ValueError, match="lag must be >= 1"):
        shrunk_ir_weights(ic_df, lag=0)

    w_base = shrunk_ir_weights(ic_df, max_weight=0.40, min_weight=0.05, lag=1)
    np.testing.assert_allclose(w_base.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    assert (w_base.to_numpy() >= 0.05 - 1e-9).all()
    assert (w_base.to_numpy() <= 0.40 + 1e-9).all()
    assert float(w_base["strong"].iloc[-1]) > float(w_base["weak"].iloc[-1])

    # Strict causality: perturbing future ICs must not alter past weights
    ic_pert = ic_df.copy()
    ic_pert.iloc[20:] = -9.0
    w_pert = shrunk_ir_weights(ic_pert, max_weight=0.40, min_weight=0.05, lag=1)
    np.testing.assert_allclose(w_base.iloc[:21].to_numpy(), w_pert.iloc[:21].to_numpy(), atol=1e-12)


@settings(max_examples=25, deadline=None)
@given(
    w_vals=st.lists(
        st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=6,
    )
)
def test_cluster_capped_weights_simplex_property(w_vals: list[float]) -> None:
    names = [f"f{i}" for i in range(len(w_vals))]
    weights = dict(zip(names, w_vals, strict=True))
    clusters = {n: f"c{i}" for i, n in enumerate(names)}
    cap = 0.50
    res = cluster_capped_weights(weights, clusters, max_cluster_weight=cap)
    assert math.isclose(sum(res.factor_weights.values()), 1.0, abs_tol=1e-9)
    for cw in res.cluster_weights.values():
        assert cw <= cap + 1e-9


def test_correlation_penalty_and_crowding_discount() -> None:
    corr = pd.DataFrame(
        [[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    pen = compute_correlation_penalty(corr, threshold=0.35, max_penalty=0.75)
    assert pen["c"] == 1.0
    assert pen["a"] < 1.0 and pen["b"] < 1.0

    w = pd.Series([0.5, 0.3, 0.2], index=["a", "b", "c"])
    pct = pd.Series([0.99, 0.50, 0.20], index=["a", "b", "c"])
    disc = apply_crowding_discount(w, pct, discount_start_pct=0.80, max_discount=0.35)
    assert math.isclose(float(disc.sum()), float(w.sum()), rel_tol=1e-9)
    assert disc["a"] < w["a"]
    assert disc["c"] > w["c"]


def test_no_private_factor_evaluation_imports() -> None:
    """Ensure alpha_governor only uses public factor_evaluation APIs (no _* private modules)."""
    from pathlib import Path
    import re

    src_root = Path(__file__).resolve().parents[1] / "src" / "alpha_governor"
    offenders: list[str] = []
    pattern = re.compile(r"\b(?:from|import)\s+factor_evaluation\._")
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(str(py_file.relative_to(src_root)))
    assert offenders == [], f"Private factor_evaluation imports found in: {offenders}"
