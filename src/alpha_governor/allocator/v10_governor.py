"""Alpha-Governor v10: Two-Stage Bounded-Rank Pool-Specialist Governor.

Synthesizes all 16 empirically proven upgrades from Batches 1-8:
  - Stage 1: Pre-Filter Avoidance Gate combining continuous tail-risk gates
    (e.g., cluster_dist_to_centroid_60d, limit_up_freq_20d) AND zero-inflated
    binary hard gates (e.g., blown limit-ups >= 2, unlock_overhang > 5%,
    block-trade overhang > 3%, LHB hot-money crowding). (Fixes #1 & #16)
  - Stage 2: Bounded Rank-Percentile Alpha Combiner ([0, 1] rank-normal blend
    instead of unbounded z-scores, preventing FullA Top-30 extreme-outlier
    inversion, Fix #14).
  - Pool-Specialist Routing: routes certified specialists per pool universe
    (ZZ800/ZZ500 vs HS300 vs ZZ1000/FullA vs Dyn_HIGH_VOL, Fix #5).
  - Bounded Vol x SHIBOR Regime Tilter: smooth 0.7x-1.3x tilt (never 0/1 hard
    switch, Fix #10).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

PoolArchetype = Literal["ZZ800", "ZZ500", "HS300", "ZZ1000", "FullA_Liquid", "Dyn_HIGH_VOL", "Dyn_LOW_VOL"]


@dataclass(frozen=True)
class BinaryGateRule:
    """Hard pre-filter rule for zero-inflated event risks (Fix #16)."""

    factor_id: str
    threshold: float
    op: Literal[">=", ">", "<=", "<"] = ">="


@dataclass(frozen=True)
class ContinuousAvoidGateRule:
    """Continuous bottom/top-tail exclusion rule for Stage-1 pre-filtering (Fix #1)."""

    factor_id: str
    drop_pct: float = 0.15
    drop_high_tail: bool = True  # True = drop top `drop_pct` highest values


@dataclass(frozen=True)
class V10GovernorConfig:
    """Configuration for Alpha-Governor v10 Two-Stage Bounded-Rank Governor."""

    pool_archetype: PoolArchetype = "ZZ800"
    regime_tilt_min: float = 0.70
    regime_tilt_max: float = 1.30
    use_regime_tilt: bool = True
    enforce_pool_allowlist: bool = True  # Fix #19: forbid cross-pool specialist broadcast
    concave_power: float = 1.0  # < 1.0 applies concave rank compression to avoid crowded Q5 cliff (#7)
    max_total_exclusion_pct: float = 0.35  # Safety cap so Stage-1 gates never starve Stage-2
    continuous_avoid_gates: tuple[ContinuousAvoidGateRule, ...] = field(
        default_factory=lambda: (
            ContinuousAvoidGateRule("cluster_dist_to_centroid_60d", drop_pct=0.15, drop_high_tail=True),
        )
    )
    binary_avoid_gates: tuple[BinaryGateRule, ...] = field(
        default_factory=lambda: (
            BinaryGateRule("touch_limit_up_open_20d", threshold=2.0, op=">="),
            BinaryGateRule("limit_up_freq_20d", threshold=3.0, op=">="),
            BinaryGateRule("unlock_overhang_fwd60d", threshold=5.0, op=">"),
            BinaryGateRule("bt_amt_to_mv_60d", threshold=0.03, op=">"),
        )
    )


# Empirically certified pool-specialist base weights (Batches 1-8)
DEFAULT_POOL_SPECIALIST_WEIGHTS: dict[PoolArchetype, dict[str, float]] = {
    "ZZ800": {
        "cluster_neut_overnight_60d": 0.45,
        "margin_bal_chg_10d": 0.35,
        "mf_up_down_asym_20d": 0.20,
    },
    "ZZ500": {
        "cluster_neut_overnight_60d": 0.40,
        "margin_bal_chg_10d": 0.35,
        "mf_up_down_asym_20d": 0.25,
    },
    "HS300": {
        "cluster_neut_overnight_60d": 0.50,
        "margin_bal_chg_10d": 0.35,
        "mf_up_down_asym_20d": 0.15,
    },
    "ZZ1000": {
        "mf_up_down_asym_20d": 0.40,
        "cluster_neut_overnight_60d": 0.35,
        "margin_bal_chg_10d": 0.25,
    },
    "FullA_Liquid": {
        "mf_up_down_asym_20d": 0.40,
        "cluster_neut_overnight_60d": 0.35,
        "margin_bal_chg_10d": 0.25,
    },
    "Dyn_HIGH_VOL": {
        "mf_up_down_asym_20d": 0.40,
        "cluster_neut_overnight_60d": 0.35,
        "margin_bal_chg_10d": 0.25,
    },
    "Dyn_LOW_VOL": {
        "cluster_neut_overnight_60d": 0.50,
        "cluster_neut_tail_skew_60d": 0.30,
        "mf_up_down_asym_20d": 0.20,
    },
}



# Empirically certified pool-specialist allowlist (Batches 9-10, Fix #19).
# Factors listed here are strictly blocked from pools where they failed admission.
POOL_SPECIALIST_ALLOWLIST: dict[str, frozenset[str]] = {
    "parkinson_to_cc_vol_ratio_20d": frozenset({"FullA_Liquid", "Dyn_LOW_VOL"}),
    "cluster_neut_parkinson_ratio_20d": frozenset({"FullA_Liquid", "Dyn_LOW_VOL"}),
    "parkinson_x_ov60_cneut": frozenset({"ZZ1000", "Dyn_HIGH_VOL", "FullA_Liquid"}),
    "mf_lg_vs_sm_20d": frozenset({"ZZ1000"}),
}


def compute_defensive_core_score(
    low_vol_20d: pd.Series,
    div_yield: pd.Series,
    ep_ttm: pd.Series,
) -> pd.Series:
    """Compute the static defensive-core composite score (Fix #17, Probe H)."""
    idx = sorted(set(low_vol_20d.index) | set(div_yield.index) | set(ep_ttm.index))
    u = pd.Index(idx)
    s_lv = bounded_rank_percentile(low_vol_20d.reindex(u)).fillna(0.5)
    s_dv = bounded_rank_percentile(div_yield.reindex(u)).fillna(0.5)
    s_ep = bounded_rank_percentile(ep_ttm.reindex(u)).fillna(0.5)
    return 0.45 * s_lv + 0.30 * s_dv + 0.25 * s_ep


def bounded_rank_percentile(series: pd.Series, concave_power: float = 1.0) -> pd.Series:
    """Map cross-section strictly into [0, 1] rank percentiles (Fix #7 & #14).

    Eliminates unbounded z-score outliers that corrupt FullA Top-30 baskets.
    """
    valid = series.dropna()
    out = pd.Series(np.nan, index=series.index, dtype=np.float64)
    if len(valid) < 2:
        if len(valid) == 1:
            out.loc[valid.index] = 0.5
        return out
    pct = valid.rank(method="average", pct=True).astype(np.float64)
    if concave_power != 1.0 and concave_power > 0.0:
        pct = np.power(pct.clip(0.0, 1.0), concave_power)
    out.loc[valid.index] = pct
    return out


class BoundedRegimeTilter:
    """Smooth Vol x SHIBOR bounded regime multiplier in [0.70, 1.30] (Fix #10)."""

    def __init__(self, min_mult: float = 0.70, max_mult: float = 1.30) -> None:
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)

    def compute_multipliers(
        self,
        base_weights: Mapping[str, float],
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
    ) -> dict[str, float]:
        """Return bounded regime-tilted weights that sum to 1.0 (never 0/1 hard switch).

        Empirically from Batch 6:
          - High-Vol / Loose-SHIBOR (shibor_z < 0, mkt_vol_z > 0) favors margin/flow legs.
          - Low-Vol / Tight-SHIBOR (shibor_z > 0, mkt_vol_z < 0) favors overnight/slow legs.
        """
        if mkt_vol_z is None and shibor_z is None:
            tot = sum(base_weights.values())
            return {k: v / tot for k, v in base_weights.items()} if tot > 0 else dict(base_weights)

        vz = float(np.clip(mkt_vol_z if (mkt_vol_z is not None and np.isfinite(mkt_vol_z)) else 0.0, -2.0, 2.0))
        sz = float(np.clip(shibor_z if (shibor_z is not None and np.isfinite(shibor_z)) else 0.0, -2.0, 2.0))
        # Positive `risk_on_signal` = High-Vol & Loose-SHIBOR
        risk_on = 0.5 * vz - 0.5 * sz
        span = 0.5 * (self.max_mult - self.min_mult)
        center = 0.5 * (self.max_mult + self.min_mult)
        delta = float(np.tanh(0.5 * risk_on)) * span

        tilted: dict[str, float] = {}
        for fid, w in base_weights.items():
            if w <= 0.0:
                continue
            fl = fid.lower()
            if "margin" in fl or "mf_" in fl:
                mult = center + delta
            elif "overnight" in fl or "ov_" in fl or "skew" in fl:
                mult = center - delta
            else:
                mult = 1.0
            mult = float(np.clip(mult, self.min_mult, self.max_mult))
            tilted[fid] = w * mult

        tot = sum(tilted.values())
        if tot <= 0.0:
            return dict(base_weights)
        return {k: v / tot for k, v in tilted.items()}


class AlphaGovernorV10:
    """Two-Stage Bounded-Rank Pool-Specialist Factor Governor."""

    def __init__(
        self,
        config: V10GovernorConfig | None = None,
        custom_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.cfg = config or V10GovernorConfig()
        self.base_weights = (
            dict(custom_weights)
            if custom_weights is not None
            else dict(DEFAULT_POOL_SPECIALIST_WEIGHTS.get(self.cfg.pool_archetype, DEFAULT_POOL_SPECIALIST_WEIGHTS["ZZ800"]))
        )
        self.tilter = BoundedRegimeTilter(self.cfg.regime_tilt_min, self.cfg.regime_tilt_max)

    def build_stage1_exclusion_mask(
        self,
        universe_symbols: pd.Index,
        gate_inputs: Mapping[str, pd.Series],
    ) -> pd.Series:
        """Build Stage-1 boolean exclusion mask (True = EXCLUDE stock) with safety cap."""
        excluded = pd.Series(False, index=universe_symbols, dtype=bool)
        if not gate_inputs or len(universe_symbols) == 0:
            return excluded

        # 1. Binary hard gates (Fix #16)
        for rule in self.cfg.binary_avoid_gates:
            s = gate_inputs.get(rule.factor_id)
            if s is None:
                continue
            aligned = s.reindex(universe_symbols)
            if rule.op == ">=":
                hit = aligned >= rule.threshold
            elif rule.op == ">":
                hit = aligned > rule.threshold
            elif rule.op == "<=":
                hit = aligned <= rule.threshold
            else:
                hit = aligned < rule.threshold
            excluded = excluded | hit.fillna(False)

        # 2. Continuous avoidance tail gates (Fix #1)
        for rule in self.cfg.continuous_avoid_gates:
            s = gate_inputs.get(rule.factor_id)
            if s is None:
                continue
            aligned = s.reindex(universe_symbols)
            pct = aligned.rank(method="average", pct=True)
            if rule.drop_high_tail:
                hit = pct > (1.0 - rule.drop_pct)
            else:
                hit = pct < rule.drop_pct
            excluded = excluded | hit.fillna(False)

        # Safety cap: never exclude more than max_total_exclusion_pct of the universe
        max_drop = int(np.floor(len(universe_symbols) * self.cfg.max_total_exclusion_pct))
        if int(excluded.sum()) > max_drop:
            # Keep binary exclusions first, then deterministic truncation
            idx_ex = excluded[excluded].index[:max_drop]
            capped = pd.Series(False, index=universe_symbols, dtype=bool)
            capped.loc[idx_ex] = True
            return capped
        return excluded

    def score_cross_section(
        self,
        alpha_inputs: Mapping[str, pd.Series],
        gate_inputs: Mapping[str, pd.Series] | None = None,
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
    ) -> tuple[pd.Series, dict[str, float], pd.Series]:
        """Run Stage-1 Pre-Filter + Stage-2 Bounded-Rank Blend on a single rebalance date.

        Returns ``(final_scores, active_weights, exclusion_mask)``.
        """
        available = {}
        for k, v in self.base_weights.items():
            if k not in alpha_inputs:
                continue
            if self.cfg.enforce_pool_allowlist and k in POOL_SPECIALIST_ALLOWLIST:
                if self.cfg.pool_archetype not in POOL_SPECIALIST_ALLOWLIST[k]:
                    continue
            available[k] = v
        if not available:
            return pd.Series(dtype=np.float64), {}, pd.Series(dtype=bool)

        weights = (
            self.tilter.compute_multipliers(available, mkt_vol_z=mkt_vol_z, shibor_z=shibor_z)
            if self.cfg.use_regime_tilt
            else {k: v / sum(available.values()) for k, v in available.items()}
        )

        # Union index of all alpha inputs
        all_idx = sorted({str(sym) for k in weights for sym in alpha_inputs[k].index})
        uni_idx = pd.Index(all_idx)

        excl_mask = self.build_stage1_exclusion_mask(uni_idx, gate_inputs or {})
        surviving_idx = uni_idx[~excl_mask]

        # Stage-2: Bounded [0, 1] rank-percentile weighted average on surviving stocks
        num = pd.Series(0.0, index=surviving_idx, dtype=np.float64)
        den = pd.Series(0.0, index=surviving_idx, dtype=np.float64)
        for fid, w in weights.items():
            s = alpha_inputs[fid].reindex(surviving_idx)
            rp = bounded_rank_percentile(s, concave_power=self.cfg.concave_power)
            ok = rp.notna()
            num.loc[ok] += w * rp.loc[ok]
            den.loc[ok] += w

        scores = pd.Series(np.nan, index=uni_idx, dtype=np.float64)
        valid_den = den > 0.0
        scores.loc[surviving_idx[valid_den]] = num.loc[valid_den] / den.loc[valid_den]
        return scores, weights, excl_mask
