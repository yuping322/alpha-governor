"""Bounded regime tilter and 4-axis causal A-share regime classifier (v11.1).

Never uses substring matching on factor names and never applies 0/1 hard switches.
Supports both v11.0 (Vol x SHIBOR) and v11.1 (4-axis causal A-share RegimeState
with asymmetric Schmitt-trigger hysteresis and one-sided stress penalty).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .._validation import require_float
from ..contracts import RegimeLabel, RegimeState


@runtime_checkable
class FactorMetaProtocol(Protocol):
    """Minimal metadata contract required for regime tilting."""

    @property
    def factor_id(self) -> str: ...

    @property
    def regime_affinity(self) -> int | float: ...


@dataclass(frozen=True)
class RegimeClassifierConfig:
    """Asymmetric Schmitt-trigger hysteresis thresholds for 4-axis A-share regime classification."""

    enter_stress_z: float = 1.75
    exit_stress_z: float = 1.10
    enter_risk_on_z: float = 0.60
    exit_risk_on_z: float = 0.15
    enter_risk_off_z: float = -0.60
    exit_risk_off_z: float = -0.15
    enter_confirm_days: int = 2
    exit_confirm_days: int = 3
    min_tilt: float = 0.70
    max_tilt: float = 1.30

    def __post_init__(self) -> None:
        for fname in (
            "enter_stress_z",
            "exit_stress_z",
            "enter_risk_on_z",
            "exit_risk_on_z",
            "enter_risk_off_z",
            "exit_risk_off_z",
            "min_tilt",
            "max_tilt",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
                raise ValueError(f"{fname} must be a finite number; got {val!r}")
        for iname in ("enter_confirm_days", "exit_confirm_days"):
            ival = getattr(self, iname)
            if isinstance(ival, bool) or not isinstance(ival, int) or ival < 1:
                raise ValueError(f"{iname} must be an int >= 1; got {ival!r}")
        if self.enter_stress_z < self.exit_stress_z:
            raise ValueError(
                f"enter_stress_z ({self.enter_stress_z}) must be >= exit_stress_z ({self.exit_stress_z})"
            )
        if self.enter_risk_on_z < self.exit_risk_on_z:
            raise ValueError(
                f"enter_risk_on_z ({self.enter_risk_on_z}) must be >= exit_risk_on_z ({self.exit_risk_on_z})"
            )
        if self.enter_risk_off_z > self.exit_risk_off_z:
            raise ValueError(
                f"enter_risk_off_z ({self.enter_risk_off_z}) must be <= exit_risk_off_z ({self.exit_risk_off_z})"
            )
        if not (0.70 <= self.min_tilt <= self.max_tilt <= 1.30):
            raise ValueError(
                f"Tilt bounds must satisfy 0.70 <= min_tilt <= max_tilt <= 1.30; "
                f"got [{self.min_tilt}, {self.max_tilt}]"
            )


class CausalAShareRegimeClassifier:
    """Strictly causal 4-axis A-share regime classifier with asymmetric Schmitt-trigger hysteresis.

    Axes (all cross-sectional/trailing causal z-scores):
      - ``breadth_z``: market breadth (% stocks above 20d MA / advancing ratio z-score)
      - ``size_spread_z``: small-vs-large return spread (CSI1000 - CSI300 20d z-score)
      - ``concentration_z``: top-decile turnover share / crowding concentration z-score
      - ``vol_ts_z``: volatility term structure (20d / 60d realized vol ratio z-score)
    """

    def __init__(self, config: RegimeClassifierConfig | None = None) -> None:
        self.cfg = config or RegimeClassifierConfig()
        self._current_label: RegimeLabel = "NEUTRAL"
        self._pending_label: RegimeLabel | None = None
        self._pending_days: int = 0

    def reset(self) -> None:
        self._current_label = "NEUTRAL"
        self._pending_label = None
        self._pending_days = 0

    @property
    def current_label(self) -> RegimeLabel:
        return self._current_label

    def update(
        self,
        *,
        breadth_z: float,
        size_spread_z: float,
        concentration_z: float,
        vol_ts_z: float,
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
        crowding_pct: float | None = None,
    ) -> RegimeState:
        """Update regime state causally for a single trading day and return ``RegimeState``."""
        for axis_name, axis_val in (
            ("breadth_z", breadth_z),
            ("size_spread_z", size_spread_z),
            ("concentration_z", concentration_z),
            ("vol_ts_z", vol_ts_z),
        ):
            if isinstance(axis_val, bool) or not isinstance(axis_val, (int, float)):
                raise TypeError(f"{axis_name} must be a real number (not bool); got {axis_val!r}")
        if not all(np.isfinite(x) for x in (breadth_z, size_spread_z, concentration_z, vol_ts_z)):
            # A data gap interrupts consecutive confirmations. Keep the last confirmed
            # internal label, but never present it as a fresh observation.
            self._pending_label = None
            self._pending_days = 0
            return RegimeState(
                mkt_vol_z=mkt_vol_z, shibor_z=shibor_z, crowding_pct=crowding_pct,
                breadth_z=breadth_z if np.isfinite(breadth_z) else None,
                size_spread_z=size_spread_z if np.isfinite(size_spread_z) else None,
                concentration_z=concentration_z if np.isfinite(concentration_z) else None,
                vol_ts_z=vol_ts_z if np.isfinite(vol_ts_z) else None,
            )
        bz = float(np.clip(breadth_z, -3.0, 3.0))
        sz = float(np.clip(size_spread_z, -3.0, 3.0))
        cz = float(np.clip(concentration_z, -3.0, 3.0))
        vz = float(np.clip(vol_ts_z, -3.0, 3.0))

        # One-sided stress score: elevated vol term structure + extreme concentration or breadth collapse
        stress_score = 0.55 * max(0.0, vz) + 0.30 * max(0.0, cz) + 0.35 * max(0.0, -bz)
        # Composite risk-on score
        risk_on_score = 0.45 * bz + 0.25 * sz - 0.15 * max(0.0, cz) - 0.35 * vz

        proposed: RegimeLabel = self._current_label
        if self._current_label == "STRESS":
            if stress_score < self.cfg.exit_stress_z:
                proposed = "RISK_OFF" if risk_on_score <= self.cfg.enter_risk_off_z else "NEUTRAL"
        else:
            if stress_score >= self.cfg.enter_stress_z:
                proposed = "STRESS"
            elif self._current_label == "RISK_ON":
                if risk_on_score <= self.cfg.exit_risk_on_z:
                    proposed = "RISK_OFF" if risk_on_score <= self.cfg.enter_risk_off_z else "NEUTRAL"
            elif self._current_label == "RISK_OFF":
                if risk_on_score >= self.cfg.exit_risk_off_z:
                    proposed = "RISK_ON" if risk_on_score >= self.cfg.enter_risk_on_z else "NEUTRAL"
            else:  # NEUTRAL
                if risk_on_score >= self.cfg.enter_risk_on_z:
                    proposed = "RISK_ON"
                elif risk_on_score <= self.cfg.enter_risk_off_z:
                    proposed = "RISK_OFF"

        if proposed != self._current_label:
            # Asymmetric confirmation: faster into STRESS/RISK_OFF, slower out
            is_entering_defensive = proposed == "STRESS" or (
                self._current_label == "NEUTRAL" and proposed in ("RISK_ON", "RISK_OFF")
            )
            req_days = (
                self.cfg.enter_confirm_days if is_entering_defensive else self.cfg.exit_confirm_days
            )
            if self._pending_label == proposed:
                self._pending_days += 1
            else:
                self._pending_label = proposed
                self._pending_days = 1
            if self._pending_days >= req_days:
                self._current_label = proposed
                self._pending_label = None
                self._pending_days = 0
        else:
            self._pending_label = None
            self._pending_days = 0

        span = 0.5 * (self.cfg.max_tilt - self.cfg.min_tilt)
        # One-sided stress penalty dampens gross_tilt sharply in STRESS
        stress_pen = 0.20 * max(0.0, stress_score - 1.0)
        raw_gross = 1.0 + span * float(np.tanh(0.45 * risk_on_score)) - stress_pen
        gross_tilt = float(np.clip(raw_gross, self.cfg.min_tilt, self.cfg.max_tilt))
        size_tilt = float(
            np.clip(1.0 + span * float(np.tanh(0.50 * sz)), self.cfg.min_tilt, self.cfg.max_tilt)
        )

        return RegimeState(
            mkt_vol_z=mkt_vol_z,
            shibor_z=shibor_z,
            crowding_pct=crowding_pct,
            breadth_z=bz,
            size_spread_z=sz,
            concentration_z=cz,
            vol_ts_z=vz,
            label=self._current_label,
            gross_tilt=gross_tilt,
            size_tilt=size_tilt,
        )


class BoundedRegimeTilter:
    """Smooth bounded regime multiplier in ``[min_mult, max_mult]``.

    Uses explicit ``FactorMeta.regime_affinity`` in ``[-1, 1]`` (and optional
    ``FactorMeta.target_regimes`` when a 4-axis ``RegimeState`` is supplied):
      - ``+1``: tilted up in Risk-On (``risk_on > 0``).
      - ``-1``: tilted up in Risk-Off / Stress (``risk_on < 0``).
      - ``0`` (or missing metadata): neutral multiplier ``1.0``.
    """

    def __init__(self, min_mult: float = 0.70, max_mult: float = 1.30) -> None:
        lo = require_float(min_mult, "min_mult", min_exclusive=0.0)
        hi = require_float(max_mult, "max_mult", min_exclusive=0.0)
        if hi < lo:
            raise ValueError(f"max_mult ({hi}) must be >= min_mult ({lo})")
        self.min_mult = lo
        self.max_mult = hi

    def compute_multipliers(
        self,
        base_weights: Mapping[str, float],
        factor_meta: Mapping[str, FactorMetaProtocol] | None = None,
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
        *,
        regime: RegimeState | None = None,
    ) -> dict[str, float]:
        """Return bounded regime-tilted weights that sum to 1.0."""
        pos_weights = {
            str(k): float(v)
            for k, v in base_weights.items()
            if v is not None and not isinstance(v, (bool, np.bool_)) and np.isfinite(float(v)) and float(v) > 0.0
        }
        if not pos_weights:
            return {}

        max_pos = max(pos_weights.values())
        if max_pos > 1e100:
            pos_weights = {k: v / max_pos for k, v in pos_weights.items()}
        tot_base = sum(pos_weights.values())
        use_four_axis = regime is not None and regime.has_four_axis_state

        if not use_four_axis and mkt_vol_z is None and shibor_z is None:
            return {k: v / tot_base for k, v in pos_weights.items()}

        if use_four_axis and regime is not None:
            bz = float(np.clip(regime.breadth_z or 0.0, -2.5, 2.5))
            sz = float(np.clip(regime.size_spread_z or 0.0, -2.5, 2.5))
            cz = float(np.clip(regime.concentration_z or 0.0, -2.5, 2.5))
            vz = float(np.clip(regime.vol_ts_z or 0.0, -2.5, 2.5))
            # One-sided stress penalty pushes risk_on negative during stress
            stress_pen = 0.40 * max(0.0, vz) + 0.25 * max(0.0, cz)
            risk_on = 0.50 * bz + 0.25 * sz - stress_pen
            active_label = regime.label
        else:
            vz = float(
                np.clip(
                    mkt_vol_z if (mkt_vol_z is not None and np.isfinite(mkt_vol_z)) else 0.0,
                    -2.0,
                    2.0,
                )
            )
            sz = float(
                np.clip(
                    shibor_z if (shibor_z is not None and np.isfinite(shibor_z)) else 0.0,
                    -2.0,
                    2.0,
                )
            )
            risk_on = 0.5 * vz - 0.5 * sz
            active_label = regime.label if regime is not None else "NEUTRAL"

        span = 0.5 * (self.max_mult - self.min_mult)
        center = 0.5 * (self.max_mult + self.min_mult)
        delta = float(np.tanh(0.5 * risk_on)) * span

        tilted: dict[str, float] = {}
        for fid, w in pos_weights.items():
            meta = factor_meta.get(fid) if factor_meta is not None else None
            raw_aff = float(meta.regime_affinity) if meta is not None else 0.0
            affinity = float(np.clip(raw_aff, -1.0, 1.0)) if np.isfinite(raw_aff) else 0.0
            target_regs: frozenset[str] = (
                getattr(meta, "target_regimes", frozenset()) if meta is not None else frozenset()
            )

            if affinity == 0.0 and not target_regs:
                mult = 1.0
            else:
                mult = center + affinity * delta
                # Conditional-regime specialist soft boost/dampening bounded in [min_mult, max_mult]
                if target_regs and use_four_axis:
                    if active_label in target_regs:
                        mult += 0.35 * span
                    else:
                        mult -= 0.35 * span
                mult = float(np.clip(mult, self.min_mult, self.max_mult))
            tilted[fid] = w * mult

        tot = sum(tilted.values())
        if tot <= 1e-12:
            return {k: v / tot_base for k, v in pos_weights.items()}
        return {k: v / tot for k, v in tilted.items()}


__all__ = [
    "BoundedRegimeTilter",
    "CausalAShareRegimeClassifier",
    "FactorMetaProtocol",
    "RegimeClassifierConfig",
]
