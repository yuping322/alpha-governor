"""Red-line point-in-time (PIT) zero-lookahead and label-leakage tests."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpha_governor.data import (
    DataSnapshot,
    compute_forward_returns,
    generate_synthetic_panel,
    slice_known_forward_returns,
)
from alpha_governor.factors.registry import FactorRegistry


def test_super_factors_zero_lookahead() -> None:
    """Perturbing all prices/volumes strictly after cutoff_date must not alter SF01..SF15 <= cutoff_date."""
    panel = generate_synthetic_panel(n_stocks=40, n_days=220, seed=42)
    snapshot = DataSnapshot(panel)
    dates = snapshot.dates
    cutoff_date = dates[150]

    registry = FactorRegistry()
    super_base, _ = registry.compute_super_factors(snapshot.panel)

    expected_sfs = [f"SF{i:02d}" for i in range(1, 16)]
    assert list(super_base.columns) == expected_sfs

    # Perturb prices, volumes, and other numeric market/flow/fundamental fields strictly AFTER cutoff_date.
    perturbed_panel = snapshot.panel.copy()
    post_mask = perturbed_panel.index.get_level_values("date") > cutoff_date
    perturb_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "turnover_rate",
        "vwap",
        "returns",
        "margin_balance",
        "north_net_inflow",
        "roe_ttm",
        "ep_pos",
        "dv_ttm",
        "rfscore7",
        "dt_retail_net",
        "gdhs_delta_5d",
        "smart_money_20d",
    ]
    for col in perturb_cols:
        if col in perturbed_panel.columns:
            perturbed_panel.loc[post_mask, col] = perturbed_panel.loc[post_mask, col] * 5.0

    super_pert, _ = registry.compute_super_factors(perturbed_panel)

    pre_mask = super_base.index.get_level_values("date") <= cutoff_date
    base_pre = super_base.loc[pre_mask]
    pert_pre = super_pert.loc[pre_mask]

    # Strict bit-for-bit identity on and before cutoff_date across all 15 Super-Factors.
    pd.testing.assert_frame_equal(
        base_pre,
        pert_pre,
        check_exact=True,
        check_dtype=True,
    )

    # Sanity check: post-cutoff values actually changed for at least some factors.
    base_post = super_base.loc[~pre_mask]
    pert_post = super_pert.loc[~pre_mask]
    diff_exists = any(
        not np.array_equal(
            base_post[col].to_numpy(dtype=float),
            pert_post[col].to_numpy(dtype=float),
            equal_nan=True,
        )
        for col in expected_sfs
    )
    assert diff_exists, "Post-cutoff perturbation had no observable effect on any Super-Factor."


def test_slice_known_forward_returns_no_future_label_leakage() -> None:
    """slice_known_forward_returns must never expose labels realizing strictly after asof_date."""
    panel = generate_synthetic_panel(n_stocks=30, n_days=120, seed=7)
    snapshot = DataSnapshot(panel)
    dates = snapshot.dates
    asof_idx = 80
    asof_date = dates[asof_idx]

    horizons = (1, 3, 5, 20)
    fwd_df = compute_forward_returns(snapshot.panel, horizons=horizons)

    # Perturb close strictly after asof_date to verify zero label leakage in values too.
    perturbed_panel = snapshot.panel.copy()
    post_mask = perturbed_panel.index.get_level_values("date") > asof_date
    perturbed_panel.loc[post_mask, "close"] = perturbed_panel.loc[post_mask, "close"] * 5.0
    fwd_pert = compute_forward_returns(perturbed_panel, horizons=horizons)

    date_to_pos = {pd.Timestamp(dt): pos for pos, dt in enumerate(dates)}

    for h in horizons:
        known = slice_known_forward_returns(fwd_df, asof_date=asof_date, horizon=h)
        assert not known.empty, f"Expected non-empty known forward returns for horizon={h}."

        known_dates = known.index.get_level_values("date")
        for dt in known_dates.unique():
            pos = date_to_pos[pd.Timestamp(dt)]
            realization_pos = pos + h
            assert realization_pos < len(dates), "Realization date out of bounds."
            realization_date = dates[realization_pos]
            assert realization_date <= asof_date, (
                f"Label leakage for horizon={h}: signal date {dt.date()} realizes on "
                f"{realization_date.date()} > asof_date {asof_date.date()}."
            )

        # Exact boundary check: dates[asof_idx - h] is included, dates[asof_idx - h + 1] is excluded.
        max_known_date = pd.Timestamp(known_dates.max())
        assert max_known_date == dates[asof_idx - h]
        assert dates[asof_idx - h + 1] not in set(known_dates.unique())

        # Values must be 100% invariant to future price perturbations after asof_date.
        known_pert = slice_known_forward_returns(fwd_pert, asof_date=asof_date, horizon=h)
        pd.testing.assert_frame_equal(
            known,
            known_pert,
            check_exact=True,
            check_dtype=True,
        )
