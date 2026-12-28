"""Round 5 deep adversarial red-team audit regression tests (v11.2.0 bug-only freeze)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.clustering.stock_cluster import (
    ledoit_wolf_shrinkage_dual,
    residualize_returns_ols,
)
from alpha_governor.contracts import ContinuousAvoidGateRule, FactorMeta
from alpha_governor.governance.governor import (
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
)


def test_b5_01_ledoit_wolf_extreme_magnitude_and_ndim_guards() -> None:
    """ledoit_wolf_shrinkage_dual must reject non-2D arrays and not overflow on 1e200 inputs."""
    with pytest.raises(ValueError, match="2D"):
        ledoit_wolf_shrinkage_dual(np.ones(10))

    shrunk, delta = ledoit_wolf_shrinkage_dual(np.full((20, 4), 1e200))
    assert shrunk.shape == (4, 4)
    assert np.all(np.isfinite(shrunk))
    assert 0.0 <= delta <= 1.0

    mat_inf = np.array([[np.inf, 1.0, -1.0], [1.0, np.nan, 0.5], [-0.5, 0.2, 1.0], [0.1, -0.1, 0.3]])
    shrunk2, delta2 = ledoit_wolf_shrinkage_dual(mat_inf)
    assert np.all(np.isfinite(shrunk2))
    assert 0.0 <= delta2 <= 1.0


def test_b5_02_residualize_returns_ols_inf_ndim_and_nan_industry() -> None:
    """residualize_returns_ols must reject non-2D, sanitize +/-Inf to NaN, and clean NaN industries."""
    with pytest.raises(ValueError, match="2D"):
        residualize_returns_ols(np.ones(6))

    out_inf = residualize_returns_ols(
        np.full((5, 4), np.inf),
        industry_labels=["A", "A", "B", "B"],
        winsorize_mad=4.0,
    )
    assert not np.any(np.isinf(out_inf))
    assert np.all(np.isnan(out_inf))

    rng = np.random.default_rng(11)
    r_mat = rng.normal(0.0, 0.02, (20, 6))
    out_nan_ind = residualize_returns_ols(
        r_mat,
        industry_labels=[float("nan"), float("nan"), "Tech", "Tech", "Fin", "Fin"],  # type: ignore[list-item]
    )
    out_empty_ind = residualize_returns_ols(
        r_mat,
        industry_labels=["", "", "Tech", "Tech", "Fin", "Fin"],
    )
    np.testing.assert_allclose(out_nan_ind, out_empty_ind, equal_nan=True)


def test_b5_03_governor_score_cross_section_rejects_bool_alpha_inputs() -> None:
    """UnifiedAlphaGovernor.score_cross_section must reject boolean alpha Series before to_numeric."""
    metas = [
        FactorMeta(
            factor_id="f1",
            family="mom",
            half_life_days=10.0,
            neutralize_mode="none",
            route="MAIN_POOL",
            gate6_pass=True,
        ),
        FactorMeta(
            factor_id="f2",
            family="val",
            half_life_days=20.0,
            neutralize_mode="none",
            route="MAIN_POOL",
            gate6_pass=True,
        ),
    ]
    gov = UnifiedAlphaGovernor(metas, UnifiedGovernorConfig(weight_mode="static_prior"))
    with pytest.raises(TypeError, match="bool"):
        gov.score_cross_section(
            {
                "f1": pd.Series({"S1": True, "S2": False, "S3": True}),
                "f2": pd.Series({"S1": 0.1, "S2": 0.2, "S3": 0.3}),
            }
        )


def test_b5_04_governor_continuous_avoid_gate_rejects_bool_series() -> None:
    """UnifiedAlphaGovernor.build_stage1_exclusion_mask must reject bool Series for continuous gates."""
    metas = [
        FactorMeta(
            factor_id="f1",
            family="mom",
            half_life_days=10.0,
            neutralize_mode="none",
            route="MAIN_POOL",
            gate6_pass=True,
        ),
    ]
    gov = UnifiedAlphaGovernor(
        metas,
        UnifiedGovernorConfig(
            continuous_avoid_gates=(ContinuousAvoidGateRule(factor_id="risk", drop_pct=0.35),),
        ),
    )
    with pytest.raises(TypeError, match="bool"):
        gov.build_stage1_exclusion_mask(
            pd.Index(["S1", "S2", "S3"]),
            gate_inputs={"risk": pd.Series({"S1": True, "S2": False, "S3": False})},
        )
