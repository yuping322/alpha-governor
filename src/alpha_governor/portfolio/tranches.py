"""Staggered multi-tranche rebalancing engine for structural turnover reduction."""

from __future__ import annotations

import math
from typing import Mapping


class StaggeredTrancheEngine:
    """Maintains N equal-capital sub-portfolios and rotates one tranche per rebalance step.

    On each rebalance date ``step_idx``, only tranche ``step_idx % n_tranches`` is
    updated to the new target weights, while the other ``n_tranches - 1`` tranches
    remain unchanged. Aggregating all tranches yields an effective turnover reduction
    of roughly ``1 / n_tranches`` compared to full-portfolio rebalancing.
    """

    def __init__(
        self,
        n_tranches: int = 3,
        seed_all_on_first: bool = True,
    ) -> None:
        if n_tranches < 1:
            raise ValueError(f"n_tranches must be >= 1, got {n_tranches}")
        self.n_tranches: int = int(n_tranches)
        self.seed_all_on_first: bool = bool(seed_all_on_first)
        self.tranches: list[dict[str, float]] = [{} for _ in range(self.n_tranches)]
        self._initialized: bool = False

    def reset(self) -> None:
        """Clear all tranche holdings and reset initialization state."""
        self.tranches = [{} for _ in range(self.n_tranches)]
        self._initialized = False

    def active_tranche_index(self, step_idx: int) -> int:
        """Return the tranche index scheduled for rotation at ``step_idx``."""
        return int(step_idx) % self.n_tranches

    def get_tranche_weights(self, step_idx: int) -> dict[str, float]:
        """Return a copy of the current weights held by the tranche for ``step_idx``."""
        idx = self.active_tranche_index(step_idx)
        return dict(self.tranches[idx])

    def update(
        self,
        step_idx: int,
        target_weights: Mapping[str, float],
    ) -> dict[str, float]:
        """Rotate tranche ``step_idx % n_tranches`` to ``target_weights`` and return aggregated weights."""
        cleaned = {
            str(sym): float(w)
            for sym, w in (target_weights or {}).items()
            if w is not None and math.isfinite(float(w)) and float(w) > 1e-12
        }

        if not self._initialized and self.seed_all_on_first:
            for i in range(self.n_tranches):
                self.tranches[i] = dict(cleaned)
            self._initialized = True
        else:
            tranche_idx = self.active_tranche_index(step_idx)
            self.tranches[tranche_idx] = dict(cleaned)
            self._initialized = True

        return self.get_aggregated_weights()

    # Alias for convenience
    rebalance = update

    def get_aggregated_weights(self) -> dict[str, float]:
        """Aggregate equal-capital sub-portfolios into combined portfolio weights."""
        aggregated: dict[str, float] = {}
        scale = 1.0 / self.n_tranches
        for tranche in self.tranches:
            for sym, w in tranche.items():
                if w > 1e-12:
                    aggregated[sym] = aggregated.get(sym, 0.0) + w * scale
        return {sym: w for sym, w in aggregated.items() if w > 1e-12}

    def mark_to_market(self, returns: Mapping[str, float]) -> dict[str, float]:
        """Drift each tranche's weights according to realized period returns."""
        for i, tranche in enumerate(self.tranches):
            if not tranche:
                continue
            drifted: dict[str, float] = {}
            total = 0.0
            for sym, w in tranche.items():
                r = float(returns.get(sym, 0.0))
                if not math.isfinite(r):
                    r = 0.0
                new_w = max(0.0, w * (1.0 + r))
                if new_w > 1e-12:
                    drifted[sym] = new_w
                    total += new_w
            if total > 1e-12:
                # Preserve the tranche's prior invested ratio if partially in cash
                prior_total = sum(tranche.values())
                norm = prior_total / total if prior_total < 1.0 - 1e-12 else 1.0 / total
                self.tranches[i] = {sym: w * norm for sym, w in drifted.items()}
            else:
                self.tranches[i] = {}
        return self.get_aggregated_weights()
