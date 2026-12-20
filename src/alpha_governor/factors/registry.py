"""Unified FactorRegistry for Alpha Governor Super-Factors (SF01–SF15)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterator, Literal, Sequence

import numpy as np
import pandas as pd

from alpha_governor.factors.base import BaseFactor, cs_rank, cs_zscore

_SF_PREFIX_RE = re.compile(r"^(sf\d{2})", re.IGNORECASE)
_SHADOW_GROUPS = frozenset({"SF15"})


def _extract_factor_id(factor: BaseFactor) -> str:
    spec = factor.spec
    fid = getattr(spec, "factor_id", None) or getattr(spec, "name", None)
    if not fid:
        return factor.__class__.__name__
    return str(fid)


def _extract_group_id(factor: BaseFactor) -> str:
    spec = factor.spec
    for attr in ("group_id", "super_factor", "sf_id", "super_factor_id"):
        val = getattr(spec, attr, None)
        if isinstance(val, str) and val.upper().startswith("SF"):
            return val.upper()
    fid = _extract_factor_id(factor)
    match = _SF_PREFIX_RE.match(fid)
    if match:
        return match.group(1).upper()
    fallback = getattr(spec, "group_id", None) or "UNKNOWN"
    return str(fallback)


def _extract_track(factor: BaseFactor) -> str:
    spec = factor.spec
    for attr in ("track", "family", "group", "category"):
        val = getattr(spec, attr, None)
        if isinstance(val, str) and val:
            return val
    return "unknown"


def _extract_horizon_days(factor: BaseFactor) -> int:
    spec = factor.spec
    for attr in ("horizon_days", "horizon"):
        val = getattr(spec, attr, None)
        if val is not None:
            return int(val)
    return 20


def _load_default_factors() -> list[BaseFactor]:
    """Collect all registered member factors from the four factor family modules."""
    from alpha_governor.factors import (
        base_fundamental,
        flow_behavior,
        pv_medium,
        pv_short,
    )

    factors: list[BaseFactor] = []
    for module in (pv_short, pv_medium, flow_behavior, base_fundamental):
        factors.extend(module.get_factors())
    return factors


class FactorRegistry:
    """Unified registry collecting member factors and aggregating SF01–SF15 Super-Factors.

    Parameters
    ----------
    factors : Sequence[BaseFactor] | None, optional
        Custom sequence of factors to register. When ``None`` (default),
        loads all factors from ``pv_short``, ``pv_medium``, ``flow_behavior``,
        and ``base_fundamental``.
    standardize : {"zscore", "rank"}, default "zscore"
        Cross-sectional standardization applied to each member factor before
        intra-family equal-weight aggregation into Super-Factors.
    zscore_clip : float | None, default 3.0
        Symmetric clipping bound applied when ``standardize == "zscore"``.
    """

    def __init__(
        self,
        factors: Sequence[BaseFactor] | None = None,
        standardize: Literal["zscore", "rank"] = "zscore",
        zscore_clip: float | None = 3.0,
    ) -> None:
        if standardize not in ("zscore", "rank"):
            raise ValueError("`standardize` must be either 'zscore' or 'rank'.")
        self.standardize = standardize
        self.zscore_clip = zscore_clip

        loaded = list(factors) if factors is not None else _load_default_factors()
        self._factors: dict[str, BaseFactor] = {}
        self._group_members: dict[str, list[str]] = defaultdict(list)

        for factor in loaded:
            fid = _extract_factor_id(factor)
            if fid in self._factors:
                raise ValueError(f"Duplicate factor_id registered: {fid!r}")
            self._factors[fid] = factor
            gid = _extract_group_id(factor)
            self._group_members[gid].append(fid)

    def __len__(self) -> int:
        return len(self._factors)

    def __iter__(self) -> Iterator[BaseFactor]:
        return iter(self._factors.values())

    def get_factor(self, factor_id: str) -> BaseFactor:
        """Return a registered member factor by its ``factor_id``."""
        return self._factors[factor_id]

    def list_factors(self) -> list[BaseFactor]:
        """Return all registered member factors in registration order."""
        return list(self._factors.values())

    def get_super_factor_ids(self) -> list[str]:
        """Return sorted list of Super-Factor group IDs (e.g. ``SF01``..``SF15``)."""
        return sorted(self._group_members.keys())

    def get_group_metadata(self) -> dict[str, dict[str, Any]]:
        """Return per-Super-Factor metadata dictionary.

        Each entry contains:
        - ``track``: horizon track label (e.g. ``short_1d``, ``medium_20d``, ``base_60d``, ``shadow``)
        - ``horizon_days``: integer holding horizon in trading days
        - ``member_ids``: ordered list of member ``factor_id`` strings
        - ``initial_state``: ``"SHADOW"`` for ``SF15``, ``"ACTIVE"`` for ``SF01``..``SF14``
        """
        metadata: dict[str, dict[str, Any]] = {}
        for sf_id in self.get_super_factor_ids():
            member_ids = list(self._group_members[sf_id])
            first_factor = self._factors[member_ids[0]]
            track = _extract_track(first_factor)
            horizon_days = _extract_horizon_days(first_factor)
            initial_state = (
                "SHADOW"
                if (sf_id in _SHADOW_GROUPS or track == "shadow")
                else "ACTIVE"
            )
            metadata[sf_id] = {
                "track": track,
                "horizon_days": horizon_days,
                "member_ids": member_ids,
                "initial_state": initial_state,
            }
        return metadata

    def compute_member_panel(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Compute all registered member factors on a ``(date, symbol)`` panel.

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by ``panel.index`` with one column per member factor.
        """
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "Expected `panel` to have a 2-level MultiIndex (date, symbol)."
            )

        columns: dict[str, pd.Series] = {}
        for fid, factor in self._factors.items():
            raw = factor.compute(panel)
            direction = int(getattr(factor.spec, "direction", 1))
            if direction == -1:
                raw = -raw
            aligned = pd.to_numeric(raw.reindex(panel.index), errors="coerce").astype(
                np.float64
            )
            aligned = aligned.replace([np.inf, -np.inf], np.nan)
            columns[fid] = aligned

        return pd.DataFrame(columns, index=panel.index)

    def _standardize_member(self, s: pd.Series) -> pd.Series:
        if self.standardize == "rank":
            return cs_rank(s) - 0.5
        return cs_zscore(s, clip=self.zscore_clip)

    def compute_super_factors(
        self,
        panel: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute member factors and intra-family equal-weight Super-Factors (SF01–SF15).

        Each Super-Factor is computed as the equal-weight mean across its
        cross-sectionally standardized member factors (ignoring NaN members
        on a given date-symbol).

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            ``(super_df, member_df)`` both indexed by ``(date, symbol)``.
        """
        member_df = self.compute_member_panel(panel)
        super_cols: dict[str, pd.Series] = {}

        for sf_id in self.get_super_factor_ids():
            member_ids = self._group_members[sf_id]
            std_members = [
                self._standardize_member(member_df[fid]) for fid in member_ids
            ]
            if len(std_members) == 1:
                sf_series = std_members[0].astype(np.float64)
            else:
                sf_series = (
                    pd.concat(std_members, axis=1)
                    .mean(axis=1, skipna=True)
                    .astype(np.float64)
                )
            sf_series = sf_series.replace([np.inf, -np.inf], np.nan)
            super_cols[sf_id] = sf_series.rename(sf_id)

        super_df = pd.DataFrame(super_cols, index=panel.index)
        return super_df, member_df


__all__ = ["FactorRegistry"]
