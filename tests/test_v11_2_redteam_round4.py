"""Round 4 deep adversarial red-team audit regression tests (v11.2.0 bug-only freeze)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_governor.audit.portfolio_beta import audit_portfolio_beta_exposure
from alpha_governor.clustering.residualizer import (
    WardClusterResidualizer,
    WardResidualizerConfig,
)
from alpha_governor.clustering.stock_cluster import (
    align_clusters_hungarian,
    compute_adjusted_rand_index,
    neutralize_by_group,
)
from alpha_governor.execution.overlay import ExecutionOverlay1d
from alpha_governor.governance.lifecycle import FactorState, LifecycleManager
from alpha_governor.governance.weights import (
    build_static9_invvol_ir_weights,
    cluster_capped_weights,
)


def test_b4_01_static9_invvol_waterfill_no_pingpong_cap_breach() -> None:
    """build_static9_invvol_ir_weights must not ping-pong above max_single_weight when some IRs are 0."""
    w = build_static9_invvol_ir_weights(
        {"f1": None, "f2": np.bool_(True), "f3": 0.5, "f4": 0.3},  # type: ignore[dict-item]
        {"f1": 0.1, "f2": 0.1, "f3": 0.0, "f4": 0.1},
        max_single_weight=0.30,
    )
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(w.values()) <= 0.30 + 1e-9


def test_b4_02_cluster_capped_weights_normalizes_dirty_cluster_labels() -> None:
    """None/NaN/blank cluster labels must collapse to C_UNCLUSTERED and obey max_cluster_weight."""
    res = cluster_capped_weights(
        {"f1": 0.4, "f2": 0.4, "f3": 0.2},
        {"f1": None, "f2": float("nan"), "f3": "C1"},  # type: ignore[dict-item]
        max_cluster_weight=0.5,
    )
    assert set(res.cluster_weights.keys()) == {"C_UNCLUSTERED", "C1"}
    assert res.cluster_weights["C_UNCLUSTERED"] == pytest.approx(0.5)
    assert res.cluster_weights["C1"] == pytest.approx(0.5)
    assert sum(res.factor_weights.values()) == pytest.approx(1.0)


def test_b4_03_residualizer_panel_datetime_and_nan_eligible_guards() -> None:
    """WardClusterResidualizer.fit_transform_panel must reject tz-aware/NaT dates and NaN eligibility."""
    dates = pd.date_range("2025-01-01", periods=25, freq="B")
    rng = np.random.default_rng(7)
    fp = pd.DataFrame(rng.normal(0.0, 1.0, (25, 6)), index=dates, columns=[f"S{i}" for i in range(6)])
    rp = pd.DataFrame(rng.normal(0.0, 0.02, (25, 6)), index=dates, columns=[f"S{i}" for i in range(6)])
    wcr = WardClusterResidualizer(
        WardResidualizerConfig(lookback_days=20, min_coverage_ratio=0.5, n_clusters=2, min_group_size=2)
    )

    with pytest.raises(ValueError, match="timezone-naive"):
        wcr.fit_transform_panel(fp.tz_localize("UTC"), rp)

    fp_nat = fp.copy()
    fp_nat.index = pd.DatetimeIndex([pd.NaT] + list(dates[1:]))
    with pytest.raises(ValueError, match="NaT"):
        wcr.fit_transform_panel(fp_nat, rp)

    elig = pd.DataFrame(True, index=dates, columns=fp.columns, dtype=object)
    elig.iloc[-1, 0] = float("nan")
    _, lbls = wcr.fit_transform_panel(fp, rp, eligible_mask=elig)
    assert lbls["S0"].iloc[-1] == "C_UNCLUSTERED"


def test_b4_04_stock_cluster_ari_align_dirty_labels_and_neutralize_bool_guard() -> None:
    """ARI and Hungarian alignment must normalize None/NaN; neutralize_by_group must reject bool."""
    ari = compute_adjusted_rand_index(
        {"S0": None, "S1": float("nan"), "S2": "C00", "S3": "C01"},  # type: ignore[dict-item]
        {"S0": "C00", "S1": "C00", "S2": "C00", "S3": "C01"},
    )
    assert np.isfinite(ari)

    aligned = align_clusters_hungarian(
        {"S0": None, "S1": float("nan"), "S2": "C00"},  # type: ignore[dict-item]
        {"S0": "C00", "S1": "C00", "S2": "C01"},
    )
    assert set(aligned.keys()) == {"S0", "S1", "S2"}

    with pytest.raises(TypeError, match="bool"):
        neutralize_by_group(
            pd.DataFrame({"f1": [True, False, True, False]}, index=["S0", "S1", "S2", "S3"]),
            {"S0": "C1", "S1": "C1", "S2": "C1", "S3": "C1"},
        )


def test_b4_05_lifecycle_nan_health_fail_closed_and_duplicate_metrics_rejected() -> None:
    """NaN/None per-group health must fail closed (COOLDOWN); duplicate metrics_df index must raise."""
    lm = LifecycleManager(initial_states={"f1": FactorState.ACTIVE})
    states = lm.update_states(
        "2025-01-10",
        pd.DataFrame({"ewm_icir": [0.3]}, index=["f1"]),
        data_health_ok={"f1": float("nan")},  # type: ignore[dict-item]
    )
    assert states["f1"] == FactorState.COOLDOWN

    with pytest.raises(ValueError, match="duplicate"):
        lm.update_states(
            "2025-01-11",
            pd.DataFrame({"ewm_icir": [0.2, -0.5]}, index=["f1", "f1"]),
        )


def test_b4_06_overlay_rejects_bool_alpha_and_sf01_scores() -> None:
    """ExecutionOverlay1d must reject boolean Series for base_alpha and sf01_scores."""
    ov = ExecutionOverlay1d()
    with pytest.raises(TypeError, match="bool"):
        ov.adjust_buy_scores(
            pd.Series({"A": 1.0, "B": 2.0}),
            pd.Series({"A": True, "B": False}),
        )
    with pytest.raises(TypeError, match="bool"):
        ov.adjust_buy_scores(
            pd.Series({"A": True, "B": False}),
            pd.Series({"A": 1.0, "B": 2.0}),
        )


def test_b4_07_portfolio_beta_series_rejects_tz_and_nat_index() -> None:
    """audit_portfolio_beta_exposure must reject tz-aware or NaT DatetimeIndex on Series."""
    dates = pd.date_range("2025-01-01", periods=25, freq="B")
    s_ok = pd.Series(np.zeros(25), index=dates)
    with pytest.raises(ValueError, match="timezone-naive"):
        audit_portfolio_beta_exposure(s_ok.tz_localize("UTC"), s_ok)

    s_nat = pd.Series(np.zeros(25), index=pd.DatetimeIndex([pd.NaT] + list(dates[1:])))
    with pytest.raises(ValueError, match="NaT"):
        audit_portfolio_beta_exposure(s_nat, s_ok)
