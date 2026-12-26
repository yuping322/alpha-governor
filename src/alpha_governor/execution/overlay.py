"""1-day SF01 execution overlay for new buy tie-breaking, overextension veto, and pending exits."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from .._numerics import is_constant_1d
from .._validation import reject_bool_numeric, require_float, require_unique_str_index


class ExecutionOverlay1d:
    """Applies daily SF01 short-term timing signals strictly to new buy candidates.

    Design guarantees:
    - Never forces sales of existing holdings based on 1-day SF01 noise.
    - Rejects (vetoes) new buy candidates in the bottom ``veto_bottom_pct`` of
      cross-sectional SF01 scores (intraday-overextended / unfavorable entry).
    - Applies SF01 only as a bounded tie-breaker / micro-adjustment (``overlay_weight``)
      among non-vetoed new buy candidates.
    - Tracks ``pending_exits`` for positions targeted for exit that are temporarily
      untradable (e.g., suspended or limit-down) so they are liquidated once tradable.
    """

    def __init__(
        self,
        overlay_weight: float = 0.15,
        veto_bottom_pct: float = 0.10,
    ) -> None:
        self.overlay_weight: float = require_float(
            overlay_weight, "overlay_weight", min_value=0.0, max_value=1.0
        )
        self.veto_bottom_pct: float = require_float(
            veto_bottom_pct, "veto_bottom_pct", min_value=0.0, max_exclusive=1.0
        )
        self.pending_exits: set[str] = set()

    @staticmethod
    def _extract_held_set(
        existing_holdings: Mapping[str, float] | Iterable[str] | None,
    ) -> set[str]:
        if existing_holdings is None:
            return set()
        if isinstance(existing_holdings, Mapping):
            return {
                str(sym)
                for sym, w in existing_holdings.items()
                if w is not None and not isinstance(w, (bool, np.bool_)) and math.isfinite(float(w)) and float(w) > 1e-12
            }
        return {str(sym) for sym in existing_holdings}

    def get_vetoed_candidates(
        self,
        sf01_scores: pd.Series | None,
        existing_holdings: Mapping[str, float] | Iterable[str] | None = None,
    ) -> set[str]:
        """Return new buy candidates falling in the bottom ``veto_bottom_pct`` of SF01."""
        if sf01_scores is None or sf01_scores.empty or self.veto_bottom_pct <= 0.0:
            return set()

        reject_bool_numeric(sf01_scores, "sf01_scores")
        scores = require_unique_str_index(sf01_scores, "sf01_scores")
        valid = scores.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            return set()

        held = self._extract_held_set(existing_holdings)
        pct_rank = valid.rank(pct=True, method="average")
        vetoed = {
            str(sym)
            for sym, rank_val in pct_rank.items()
            if str(sym) not in held and float(rank_val) <= self.veto_bottom_pct
        }
        return vetoed

    def adjust_buy_scores(
        self,
        base_alpha: pd.Series,
        sf01_scores: pd.Series | None,
        existing_holdings: Mapping[str, float] | Iterable[str] | None = None,
    ) -> tuple[pd.Series, set[str]]:
        """Apply SF01 tie-breaker and bottom-percentile veto to new buy candidates only.

        Existing holdings keep their exact ``base_alpha`` scores untouched.
        Vetoed new buy candidates receive ``np.nan`` so the optimizer skips them.
        """
        reject_bool_numeric(base_alpha, "base_alpha")
        adjusted = require_unique_str_index(base_alpha, "base_alpha").astype(float)

        if sf01_scores is None or sf01_scores.empty:
            return adjusted, set()

        reject_bool_numeric(sf01_scores, "sf01_scores")
        held = self._extract_held_set(existing_holdings)
        vetoed = self.get_vetoed_candidates(sf01_scores, held)

        sf01 = require_unique_str_index(sf01_scores, "sf01_scores").astype(float)
        valid_sf01 = sf01.replace([np.inf, -np.inf], np.nan).dropna()
        if valid_sf01.empty:
            return adjusted, vetoed

        # Scale SF01 adjustment to base_alpha dispersion so held vs new stay comparable.
        base_valid = adjusted[np.isfinite(adjusted)]
        base_arr = base_valid.to_numpy(dtype=np.float64)
        if base_arr.size <= 1 or is_constant_1d(base_arr):
            base_std = 1.0
        else:
            b_max = float(np.max(np.abs(base_arr)))
            if b_max > 1e100:
                base_std = float(np.std(base_arr / b_max, ddof=0)) * b_max
            else:
                base_std = float(np.std(base_arr, ddof=0))
            if not math.isfinite(base_std) or base_std <= 0.0:
                base_std = 1.0

        # Centered percentile rank in [-1, +1] acts as a bounded, outlier-safe tie-breaker.
        sf01_centered = (valid_sf01.rank(pct=True, method="average") - 0.5) * 2.0

        fmax = float(np.finfo(np.float64).max)
        for sym in adjusted.index:
            if sym in held:
                continue
            if sym in vetoed:
                adjusted.loc[sym] = np.nan
            elif sym in sf01_centered.index and math.isfinite(float(adjusted.loc[sym])):
                base_val = float(adjusted.loc[sym])
                delta = self.overlay_weight * base_std * float(sf01_centered.loc[sym])
                if not math.isfinite(delta):
                    delta = math.copysign(fmax, delta) if not math.isnan(delta) else 0.0
                cand = base_val + delta
                if not math.isfinite(cand):
                    cand = fmax if (base_val >= 0.0 and delta >= 0.0) else -fmax
                adjusted.loc[sym] = cand

        return adjusted, vetoed

    def reconcile_execution(
        self,
        target_weights: Mapping[str, float],
        current_weights: Mapping[str, float] | None,
        tradable_mask: pd.Series,
        sf01_scores: pd.Series | None = None,
    ) -> dict[str, float]:
        """Reconcile target weights against tradability, pending exits, and SF01 buy veto.

        - Existing holdings targeted for exit (or already in ``pending_exits``) are sold if
          tradable; otherwise they remain held and are recorded in ``self.pending_exits``.
        - Existing holdings kept in ``target_weights`` are never vetoed by SF01.
        - New buy candidates in the bottom ``veto_bottom_pct`` of SF01 are skipped.
        - Non-vetoed new buy candidates receive a micro-adjustment proportional to
          ``overlay_weight`` and are scaled within remaining available capital.
        """
        current = {
            str(sym): float(w)
            for sym, w in (current_weights or {}).items()
            if w is not None and not isinstance(w, (bool, np.bool_)) and math.isfinite(float(w)) and float(w) > 1e-12
        }
        target = {
            str(sym): float(w)
            for sym, w in (target_weights or {}).items()
            if w is not None and not isinstance(w, (bool, np.bool_)) and math.isfinite(float(w)) and float(w) > 1e-12
        }

        mask = (
            require_unique_str_index(tradable_mask, "tradable_mask")
            if tradable_mask is not None
            else pd.Series(dtype=bool)
        )

        def _is_tradable(sym: str) -> bool:
            val = mask.get(sym, False)
            if pd.isna(val):
                return False
            return bool(val)

        # Prune stale pending_exits that are no longer held.
        self.pending_exits.intersection_update(current.keys())

        vetoed_buys = self.get_vetoed_candidates(sf01_scores, existing_holdings=current)

        # Prepare centered SF01 micro-adjustment for new buy candidates.
        sf01_centered: pd.Series = pd.Series(dtype=float)
        if sf01_scores is not None and not sf01_scores.empty:
            reject_bool_numeric(sf01_scores, "sf01_scores")
            sf01 = require_unique_str_index(sf01_scores, "sf01_scores").astype(float)
            valid_sf01 = sf01.replace([np.inf, -np.inf], np.nan).dropna()
            if not valid_sf01.empty:
                sf01_centered = (valid_sf01.rank(pct=True, method="average") - 0.5) * 2.0

        locked_weights: dict[str, float] = {}
        tradable_targets: dict[str, float] = {}

        # 1. Process existing holdings and pending exits.
        for sym, curr_w in current.items():
            wants_exit = (sym not in target) or (sym in self.pending_exits)
            if wants_exit:
                if _is_tradable(sym):
                    self.pending_exits.discard(sym)
                else:
                    locked_weights[sym] = curr_w
                    self.pending_exits.add(sym)
            else:
                if _is_tradable(sym):
                    tradable_targets[sym] = target[sym]
                else:
                    locked_weights[sym] = curr_w

        # 2. Process new buy candidates (SF01 veto + micro-adjustment).
        for sym, targ_w in target.items():
            if sym in current:
                continue
            if not _is_tradable(sym):
                continue
            if sym in vetoed_buys:
                continue

            adj_w = targ_w
            if sym in sf01_centered.index and self.overlay_weight > 0.0:
                multiplier = max(0.5, 1.0 + self.overlay_weight * float(sf01_centered.loc[sym]))
                adj_w = targ_w * multiplier
            tradable_targets[sym] = adj_w

        # 3. Combine locked positions and tradable targets within total capital <= 1.0.
        locked_total = sum(locked_weights.values())
        available_budget = max(0.0, 1.0 - locked_total)

        executed: dict[str, float] = dict(locked_weights)
        if tradable_targets and available_budget > 1e-12:
            max_t = max(tradable_targets.values())
            if max_t > 1e100:
                scaled_t = {sym: w / max_t for sym, w in tradable_targets.items()}
                scaled_sum = sum(scaled_t.values())
                if scaled_sum > 0.0:
                    for sym, sw in scaled_t.items():
                        executed[sym] = sw * (available_budget / scaled_sum)
            else:
                tradable_total = sum(tradable_targets.values())
                if tradable_total > 1e-12:
                    scale = available_budget / tradable_total if tradable_total > available_budget else 1.0
                    for sym, w in tradable_targets.items():
                        executed[sym] = w * scale

        return {sym: float(w) for sym, w in executed.items() if w > 1e-12}

    def process_pending_exits(
        self,
        current_weights: Mapping[str, float],
        tradable_mask: pd.Series,
    ) -> tuple[dict[str, float], list[str]]:
        """Liquidate any pending exits that have become tradable on a non-rebalance day."""
        updated = {
            str(sym): float(w)
            for sym, w in (current_weights or {}).items()
            if w is not None and not isinstance(w, (bool, np.bool_)) and math.isfinite(float(w)) and float(w) > 1e-12
        }
        mask = (
            require_unique_str_index(tradable_mask, "tradable_mask")
            if tradable_mask is not None
            else pd.Series(dtype=bool)
        )

        self.pending_exits.intersection_update(updated.keys())
        executed_exits: list[str] = []

        for sym in sorted(self.pending_exits):
            val = mask.get(sym, False)
            if not pd.isna(val) and bool(val):
                updated.pop(sym, None)
                executed_exits.append(sym)

        for sym in executed_exits:
            self.pending_exits.discard(sym)

        return updated, executed_exits
