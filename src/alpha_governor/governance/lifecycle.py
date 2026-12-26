"""Operational 5-state factor lifecycle state machine with hysteresis and emergency isolation.

Distinct from the stateless research diagnostic ``factor_evaluation.evaluate_factor_lifecycle``
(which produces a 4-state historical series over realized ICs), this manager maintains
stateful dwell-time hysteresis and emergency data-health isolation for live governance.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from .._validation import require_float, require_int, require_non_empty_str


class FactorState(str, Enum):
    """Lifecycle states for a governed factor group."""

    CANDIDATE = "CANDIDATE"
    SHADOW = "SHADOW"
    ACTIVE = "ACTIVE"
    COOLDOWN = "COOLDOWN"
    RETIRED = "RETIRED"


@dataclass(frozen=True)
class LifecycleConfig:
    """Configuration thresholds and hysteresis timers for factor lifecycle transitions."""

    min_active_periods: int = 4
    cooldown_periods: int = 4
    demote_icir_thresh: float = -0.05
    recover_icir_thresh: float = 0.10
    retire_cooldown_limit: int = 8
    shadow_periods: int = 4
    promote_icir_thresh: float = 0.10
    icir_column: str = "ewm_icir"

    def __post_init__(self) -> None:
        require_int(self.min_active_periods, "min_active_periods", min_value=1)
        require_int(self.cooldown_periods, "cooldown_periods", min_value=1)
        require_float(self.demote_icir_thresh, "demote_icir_thresh")
        require_float(self.recover_icir_thresh, "recover_icir_thresh")
        require_int(self.retire_cooldown_limit, "retire_cooldown_limit", min_value=1)
        require_int(self.shadow_periods, "shadow_periods", min_value=1)
        require_float(self.promote_icir_thresh, "promote_icir_thresh")
        require_non_empty_str(self.icir_column, "icir_column")
        if self.demote_icir_thresh > self.recover_icir_thresh:
            raise ValueError(
                f"demote_icir_thresh ({self.demote_icir_thresh}) must be <= "
                f"recover_icir_thresh ({self.recover_icir_thresh})"
            )
        if self.demote_icir_thresh > self.promote_icir_thresh:
            raise ValueError(
                f"demote_icir_thresh ({self.demote_icir_thresh}) must be <= "
                f"promote_icir_thresh ({self.promote_icir_thresh})"
            )
        if self.retire_cooldown_limit < self.cooldown_periods:
            raise ValueError(
                f"retire_cooldown_limit ({self.retire_cooldown_limit}) must be >= "
                f"cooldown_periods ({self.cooldown_periods})"
            )


class LifecycleManager:
    """Manage 5-state lifecycle transitions, dwell-time hysteresis, and audit logging.

    State transitions:
    - ``CANDIDATE -> SHADOW``: ICIR meets ``promote_icir_thresh``.
    - ``SHADOW -> ACTIVE``: dwell time >= ``shadow_periods`` and ICIR >= ``promote_icir_thresh``.
    - ``SHADOW -> CANDIDATE``: ICIR <= ``demote_icir_thresh``.
    - ``ACTIVE -> COOLDOWN``:
      * Emergency isolation when ``data_health_ok`` is ``False`` (bypasses ``min_active_periods``).
      * Performance demotion when ``periods_in_state >= min_active_periods`` and
        ICIR < ``demote_icir_thresh``.
    - ``COOLDOWN -> ACTIVE``: ``periods_in_state >= cooldown_periods``, data is healthy,
      and ICIR >= ``recover_icir_thresh``.
    - ``COOLDOWN -> RETIRED``: ``periods_in_state >= retire_cooldown_limit`` and
      ICIR < ``recover_icir_thresh`` (while data is healthy).
    - ``RETIRED``: terminal state.
    """

    def __init__(
        self,
        config: LifecycleConfig | None = None,
        initial_states: dict[str, FactorState] | None = None,
    ) -> None:
        self.config: LifecycleConfig = config or LifecycleConfig()
        self.states: dict[str, FactorState] = {}
        self.periods_in_state: dict[str, int] = {}
        self.history: list[dict[str, Any]] = []
        self._last_asof_key: str | None = None
        self._last_asof_ts: pd.Timestamp | None = None
        self._pre_last_states: dict[str, FactorState] = {}
        self._pre_last_periods: dict[str, int] = {}
        self._pre_last_history_len: int = 0

        if initial_states:
            for group, state in initial_states.items():
                self.register_group(group, initial_state=state)

    def register_group(
        self,
        group: str,
        initial_state: FactorState = FactorState.CANDIDATE,
    ) -> None:
        """Register a factor group with an initial lifecycle state."""
        require_non_empty_str(group, "group")
        state = FactorState(initial_state)
        self.states[group] = state
        self.periods_in_state[group] = 0

    def get_state(self, group: str) -> FactorState:
        """Return the current ``FactorState`` for a registered group."""
        return self.states[group]

    def get_active_groups(self) -> list[str]:
        """Return sorted list of groups currently in ``FactorState.ACTIVE``."""
        return sorted(g for g, s in self.states.items() if s == FactorState.ACTIVE)

    def _extract_icir(self, metrics_df: pd.DataFrame, group: str) -> float:
        """Extract the governing ICIR metric for ``group`` from ``metrics_df``."""
        if metrics_df is None or metrics_df.empty or group not in metrics_df.index:
            return float("nan")

        row = metrics_df.loc[group]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]

        def _coerce_finite(raw_v: Any) -> float | None:
            if raw_v is None or isinstance(raw_v, (bool, np.bool_)):
                return None
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                return None
            return fv if np.isfinite(fv) else None

        primary = self.config.icir_column
        if primary in row.index:
            val = _coerce_finite(row[primary])
            if val is not None:
                return val

        for fallback in ("icir", "ewm_icir"):
            if fallback != primary and fallback in row.index:
                val = _coerce_finite(row[fallback])
                if val is not None:
                    return val

        return float("nan")

    @staticmethod
    def _resolve_health(
        group: str,
        data_health_ok: dict[str, bool] | bool | None,
    ) -> bool:
        """Resolve per-group data health flag (defaults to True when omitted)."""
        if data_health_ok is None:
            return True
        if isinstance(data_health_ok, (bool, np.bool_)):
            return bool(data_health_ok)
        if group not in data_health_ok:
            return True
        raw_flag = data_health_ok[group]
        if raw_flag is None or (not isinstance(raw_flag, (bool, np.bool_)) and bool(pd.isna(raw_flag))):
            return False
        return bool(raw_flag)

    def _record_transition(
        self,
        asof_date: Any,
        group: str,
        from_state: FactorState,
        to_state: FactorState,
        periods_in_prev_state: int,
        icir: float,
        data_health_ok: bool,
        reason: str,
    ) -> None:
        """Apply a state transition, reset dwell counter, and append to audit history."""
        self.states[group] = to_state
        self.periods_in_state[group] = 0
        self.history.append(
            {
                "asof_date": str(asof_date),
                "group": group,
                "from_state": from_state.value,
                "to_state": to_state.value,
                "periods_in_prev_state": int(periods_in_prev_state),
                "icir": None if not np.isfinite(icir) else float(icir),
                "data_health_ok": bool(data_health_ok),
                "reason": reason,
            }
        )

    def update_states(
        self,
        asof_date: Any,
        metrics_df: pd.DataFrame,
        data_health_ok: dict[str, bool] | bool | None = None,
    ) -> dict[str, FactorState]:
        """Advance all tracked (and newly observed) factor groups by one evaluation period.

        Parameters
        ----------
        asof_date : Any
            Evaluation timestamp or date label recorded in the transition audit log.
        metrics_df : pd.DataFrame
            Per-group evaluation metrics indexed by group name (e.g. output of
            ``evaluate_factor_window``).
        data_health_ok : dict[str, bool] | bool | None, optional
            Global boolean or per-group mapping indicating data health. Any group
            with ``False`` in ``ACTIVE`` or ``SHADOW`` is immediately isolated to
            ``COOLDOWN`` regardless of ``min_active_periods``.

        Returns
        -------
        dict[str, FactorState]
            Updated mapping of group name to ``FactorState``.
        """
        if metrics_df is not None and not metrics_df.empty and metrics_df.index.astype(str).has_duplicates:
            raise ValueError("metrics_df contains duplicate group labels")

        # Same-date idempotency: re-calling update_states for the same asof_date
        # restores the pre-date snapshot before re-evaluating transitions.
        date_key: str | None = None
        if asof_date is not None:
            parsed_ts: pd.Timestamp | None = None
            if not isinstance(asof_date, (bool, np.bool_)):
                try:
                    cand_ts = pd.Timestamp(asof_date)
                    if not pd.isna(cand_ts) and cand_ts.tzinfo is None:
                        parsed_ts = cand_ts
                except (ValueError, TypeError):
                    parsed_ts = None
            date_key = (
                asof_date.isoformat()
                if isinstance(asof_date, pd.Timestamp)
                else str(asof_date)
            )
            if (
                parsed_ts is not None
                and self._last_asof_ts is not None
                and parsed_ts < self._last_asof_ts
            ):
                raise ValueError(
                    f"asof_date must be monotonically non-decreasing; got {asof_date!r} < {self._last_asof_ts.isoformat()}"
                )
            if date_key == self._last_asof_key or (
                parsed_ts is not None and self._last_asof_ts is not None and parsed_ts == self._last_asof_ts
            ):
                self.states = dict(self._pre_last_states)
                self.periods_in_state = dict(self._pre_last_periods)
                del self.history[self._pre_last_history_len :]
            else:
                self._last_asof_key = date_key
                if parsed_ts is not None:
                    self._last_asof_ts = parsed_ts
                self._pre_last_states = dict(self.states)
                self._pre_last_periods = dict(self.periods_in_state)
                self._pre_last_history_len = len(self.history)

        # Ensure any groups present in metrics_df or data_health_ok are registered.
        observed_groups: set[str] = set(self.states.keys())
        if metrics_df is not None and not metrics_df.empty:
            if metrics_df.index.astype(str).has_duplicates:
                raise ValueError("metrics_df contains duplicate group index labels")
            observed_groups.update(str(idx) for idx in metrics_df.index)
        if isinstance(data_health_ok, Mapping):
            observed_groups.update(str(k) for k in data_health_ok)

        for group in sorted(observed_groups):
            if group not in self.states:
                self.register_group(group, initial_state=FactorState.CANDIDATE)

            state = self.states[group]
            if state == FactorState.RETIRED:
                self.periods_in_state[group] += 1
                continue

            icir = self._extract_icir(metrics_df, group)
            health_ok = self._resolve_health(group, data_health_ok)

            # Emergency isolation on bad data bypasses min_active_periods.
            if not health_ok:
                prev_periods = self.periods_in_state[group]
                if state in (FactorState.ACTIVE, FactorState.SHADOW):
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.COOLDOWN,
                        periods_in_prev_state=prev_periods,
                        icir=icir,
                        data_health_ok=False,
                        reason="emergency_data_health_isolation",
                    )
                # Hold CANDIDATE or COOLDOWN during data outage without penalizing
                # toward retirement or allowing premature recovery.
                continue

            # Healthy period: advance dwell counter in current state.
            self.periods_in_state[group] += 1
            dwell = self.periods_in_state[group]

            if not np.isfinite(icir):
                continue

            if state == FactorState.CANDIDATE:
                if icir >= self.config.promote_icir_thresh:
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.SHADOW,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="candidate_promoted_to_shadow",
                    )

            elif state == FactorState.SHADOW:
                if icir <= self.config.demote_icir_thresh:
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.CANDIDATE,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="shadow_demoted_to_candidate",
                    )
                elif (
                    dwell >= self.config.shadow_periods
                    and icir >= self.config.promote_icir_thresh
                ):
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.ACTIVE,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="shadow_promoted_to_active",
                    )

            elif state == FactorState.ACTIVE:
                if (
                    dwell >= self.config.min_active_periods
                    and icir < self.config.demote_icir_thresh
                ):
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.COOLDOWN,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="icir_below_demote_threshold",
                    )

            elif state == FactorState.COOLDOWN:
                if (
                    dwell >= self.config.cooldown_periods
                    and icir >= self.config.recover_icir_thresh
                ):
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.ACTIVE,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="icir_recovered_from_cooldown",
                    )
                elif (
                    dwell >= self.config.retire_cooldown_limit
                    and icir < self.config.recover_icir_thresh
                ):
                    self._record_transition(
                        asof_date=asof_date,
                        group=group,
                        from_state=state,
                        to_state=FactorState.RETIRED,
                        periods_in_prev_state=dwell,
                        icir=icir,
                        data_health_ok=True,
                        reason="cooldown_limit_exceeded",
                    )

        return dict(self.states)
