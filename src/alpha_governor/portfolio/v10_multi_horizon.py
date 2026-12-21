"""Alpha-Governor v10 Dual-Horizon Staggered & Half-Life-Adaptive Portfolio Executor.

Implements Fixes #9, #13, #14, and #15:
  - Fix #9: Dual-horizon sleeves (20d medium + 40d slow) so slow factors (HL >= 40d)
    are not over-traded on 20d cadence and fast factors do not suffer cost suicide.
  - Fix #13: Multi-tranche staggered execution (e.g., 4 weekly tranches) eliminating
    single-start-date phase-shift luck (12.7% spread observed on margin_10d).
  - Fix #15: Hard single-industry cap (<= 20%) + Half-life-adaptive sell-buffer
    (no/tight buffer for HL < 15d; wide Top-40% buffer for HL >= 40d).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class V10SleeveConfig:
    """Configuration for a single horizon sleeve inside Alpha-Governor v10."""

    name: str
    horizon_days: int
    n_tranches: int
    top_k: int
    factor_half_life_days: float
    industry_cap: float = 0.20
    max_single_weight: float = 0.07

    @property
    def sell_buffer_pct(self) -> float:
        """Half-life-adaptive sell buffer (Fix #15): tight for fast, wide for slow."""
        if self.factor_half_life_days < 15.0:
            return 0.0  # No stale holding buffer for fast signals
        if self.factor_half_life_days < 35.0:
            return 0.25  # Keep if still within Top-25%
        return 0.40  # Slow sleeve: keep if still within Top-40%


def select_capped_buffered_basket(
    scores: pd.Series,
    prev_holdings: dict[str, float],
    ind_map: Mapping[str, str],
    top_k: int,
    sell_buffer_pct: float,
    industry_cap: float = 0.20,
    max_single_weight: float = 0.07,
) -> dict[str, float]:
    """Deterministic Top-K selection with half-life-adaptive sell buffer & hard sector cap."""
    valid = scores.dropna()
    n = len(valid)
    if n == 0 or top_k <= 0:
        return {}

    # Deterministic tie-breaking by symbol ascending
    ranked = sorted(
        [(str(sym), float(val)) for sym, val in valid.items()],
        key=lambda x: (-x[1], x[0]),
    )
    ranked_syms = [s for s, _ in ranked]
    rank_pos = {s: idx for idx, s in enumerate(ranked_syms)}
    eff_k = min(top_k, n)
    max_per_ind = max(1, int(np.floor(eff_k * industry_cap))) if industry_cap < 1.0 else eff_k

    selected: list[str] = []
    ind_cnt: dict[str, int] = {}

    # Step 1: Retain existing holdings inside the half-life-adaptive sell buffer
    if sell_buffer_pct > 0.0 and prev_holdings:
        buf_cut = max(eff_k, int(round(n * sell_buffer_pct)))
        kept = [s for s in prev_holdings if s in rank_pos and rank_pos[s] < buf_cut]
        kept.sort(key=lambda s: (rank_pos[s], s))
        for sym in kept:
            if len(selected) >= eff_k:
                break
            ind = str(ind_map.get(sym, "OTHER"))
            if ind_cnt.get(ind, 0) < max_per_ind:
                selected.append(sym)
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # Step 2: Fill remaining slots from highest ranked candidates respecting sector cap
    for sym in ranked_syms:
        if len(selected) >= eff_k:
            break
        if sym in selected:
            continue
        ind = str(ind_map.get(sym, "OTHER"))
        if ind_cnt.get(ind, 0) < max_per_ind:
            selected.append(sym)
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # Fallback if sector cap prevented filling full basket
    if len(selected) < eff_k:
        for sym in ranked_syms:
            if len(selected) >= eff_k:
                break
            if sym not in selected:
                selected.append(sym)

    if not selected:
        return {}
    raw_w = 1.0 / len(selected)
    eff_w = min(raw_w, max_single_weight)
    weights = {s: eff_w for s in selected}
    tot = sum(weights.values())
    if tot > 0:
        weights = {s: w / tot for s, w in weights.items()}
    return weights


class DualHorizonStaggeredExecutor:
    """Combines multiple horizon sleeves (e.g. 20d staggered + 40d slow) into daily target weights."""

    def __init__(
        self,
        sleeves: list[tuple[V10SleeveConfig, float]],
    ) -> None:
        if not sleeves:
            raise ValueError("At least one sleeve is required.")
        total_w = sum(w for _, w in sleeves)
        if total_w <= 0.0:
            raise ValueError("Sleeve weights must sum to a positive value.")
        self.sleeves: list[tuple[V10SleeveConfig, float]] = [
            (cfg, w / total_w) for cfg, w in sleeves
        ]
        # Per-sleeve, per-tranche previous holdings
        self._tranche_holdings: dict[str, list[dict[str, float]]] = {
            cfg.name: [{} for _ in range(max(1, cfg.n_tranches))]
            for cfg, _ in self.sleeves
        }

    def step(
        self,
        day_index: int,
        sleeve_scores: Mapping[str, pd.Series],
        ind_map: Mapping[str, str],
    ) -> dict[str, float]:
        """Update any tranche scheduled on ``day_index`` and return blended target weights."""
        blended: dict[str, float] = {}
        for cfg, sleeve_w in self.sleeves:
            n_tr = max(1, cfg.n_tranches)
            step_days = max(1, cfg.horizon_days // n_tr)
            tranches = self._tranche_holdings[cfg.name]

            if day_index % step_days == 0:
                tranche_id = (day_index // step_days) % n_tr
                scores = sleeve_scores.get(cfg.name)
                if scores is not None and not scores.dropna().empty:
                    tranches[tranche_id] = select_capped_buffered_basket(
                        scores=scores,
                        prev_holdings=tranches[tranche_id],
                        ind_map=ind_map,
                        top_k=cfg.top_k,
                        sell_buffer_pct=cfg.sell_buffer_pct,
                        industry_cap=cfg.industry_cap,
                        max_single_weight=cfg.max_single_weight,
                    )

            active_tranches = [t for t in tranches if t]
            if not active_tranches:
                continue
            tr_w = sleeve_w / len(active_tranches)
            for t_map in active_tranches:
                for sym, w in t_map.items():
                    blended[sym] = blended.get(sym, 0.0) + w * tr_w

        tot = sum(blended.values())
        if tot > 0:
            blended = {s: w / tot for s, w in blended.items()}
        return blended


def build_static_hybrid_executor(
    top_k: int,
    mode: str = "balanced_50_50",
    *,
    industry_cap: float = 0.20,
    max_single_weight: float = 0.07,
) -> DualHorizonStaggeredExecutor:
    """Construct a static 3-sleeve Offensive + Defensive-Core executor (Fixes #17 & #20).

    Dynamic realized-vol timing was falsified 4/4 pools in Probe J (whipsaw & +50% TO),
    so sleeve allocations are intentionally static structural anchors.
    """
    if mode == "offense_only":
        sleeves = [
            (V10SleeveConfig("med_20d", 20, 4, top_k, 12.0, industry_cap, max_single_weight), 0.55),
            (V10SleeveConfig("slow_40d", 40, 2, top_k, 48.0, industry_cap, max_single_weight), 0.45),
        ]
    elif mode == "enhanced_70_30":
        sleeves = [
            (V10SleeveConfig("med_20d", 20, 4, top_k, 12.0, industry_cap, max_single_weight), 0.40),
            (V10SleeveConfig("slow_40d", 40, 2, top_k, 48.0, industry_cap, max_single_weight), 0.30),
            (V10SleeveConfig("def_40d", 40, 2, top_k, 60.0, industry_cap, max_single_weight), 0.30),
        ]
    elif mode == "balanced_50_50":
        sleeves = [
            (V10SleeveConfig("med_20d", 20, 4, top_k, 12.0, industry_cap, max_single_weight), 0.28),
            (V10SleeveConfig("slow_40d", 40, 2, top_k, 48.0, industry_cap, max_single_weight), 0.22),
            (V10SleeveConfig("def_40d", 40, 2, top_k, 60.0, industry_cap, max_single_weight), 0.50),
        ]
    else:
        raise ValueError(f"Unsupported hybrid mode: {mode!r}. Use 'offense_only', 'enhanced_70_30', or 'balanced_50_50'.")
    return DualHorizonStaggeredExecutor(sleeves)
