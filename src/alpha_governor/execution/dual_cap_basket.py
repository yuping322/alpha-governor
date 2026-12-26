"""Dual-cap buffered basket construction fusing v9 cluster caps with v10 half-life sell buffers."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .._validation import (
    reject_bool_numeric,
    require_bool,
    require_float,
    require_int,
    require_unique_str_index,
)
from ..clustering.stock_cluster import UNCLUSTERED_LABEL
from .overlay import ExecutionOverlay1d

WeightingMode = Literal["equal", "sqrt_cap", "score_tilt"]
_VALID_WEIGHTING_MODES: frozenset[str] = frozenset({"equal", "sqrt_cap", "score_tilt"})
DEFAULT_INDUSTRY_LABEL = "UNKNOWN"


def half_life_sell_buffer_pct(factor_half_life_days: float) -> float:
    """Return the half-life-adaptive sell buffer percentile cutoff.

    - Fast signals (``half_life < 15d``): ``0.0`` (no stale-holding buffer).
    - Medium signals (``15d <= half_life < 35d``): ``0.25`` (retain inside Top-25%).
    - Slow signals (``half_life >= 35d``): ``0.40`` (retain inside Top-40%).
    """
    if isinstance(factor_half_life_days, bool):
        raise TypeError(f"factor_half_life_days must be a real number (not bool); got {factor_half_life_days!r}")
    hl = float(factor_half_life_days)
    if not math.isfinite(hl) or hl < 15.0:
        return 0.0
    if hl < 35.0:
        return 0.25
    return 0.40


@dataclass(frozen=True)
class DualCapBasketConfig:
    """Configuration for dual-cap (industry + cluster) half-life-buffered basket selection."""

    top_k: int = 40
    sell_buffer_pct: float = 0.0
    industry_cap: float = 0.20
    cluster_cap: float = 0.35
    unclustered_cap: float = 0.10
    max_single_weight: float = 0.07
    max_rebalance_turnover: float | None = None
    weighting_mode: WeightingMode = "equal"
    score_tilt: float = 1.2
    enforce_weight_caps: bool = True
    default_industry: str = DEFAULT_INDUSTRY_LABEL

    def __post_init__(self) -> None:
        require_int(self.top_k, "top_k", min_value=0)
        require_float(self.sell_buffer_pct, "sell_buffer_pct", min_value=0.0, max_value=1.0)
        for name in ("industry_cap", "cluster_cap", "unclustered_cap", "max_single_weight"):
            require_float(getattr(self, name), name, min_exclusive=0.0, max_value=1.0)
        if self.max_rebalance_turnover is not None:
            require_float(
                self.max_rebalance_turnover,
                "max_rebalance_turnover",
                min_value=0.0,
                max_value=1.0,
            )
        if self.weighting_mode not in _VALID_WEIGHTING_MODES:
            raise ValueError(
                f"Unsupported weighting_mode: {self.weighting_mode!r}. "
                f"Expected one of {sorted(_VALID_WEIGHTING_MODES)}."
            )
        require_float(self.score_tilt, "score_tilt", min_value=0.0)
        require_bool(self.enforce_weight_caps, "enforce_weight_caps")


def _sanitize_holdings(holdings: Mapping[str, float] | None) -> dict[str, float]:
    """Return finite, strictly positive holdings keyed by string symbol."""
    if not holdings:
        return {}
    clean: dict[str, float] = {}
    for sym, w in holdings.items():
        if w is None or isinstance(w, (bool, np.bool_)):
            continue
        fw = float(w)
        if math.isfinite(fw) and fw > 1e-12:
            clean[str(sym)] = fw
    return clean


def _flag(mask: pd.Series | None, sym: str, default: bool = False) -> bool:
    if mask is None or sym not in mask.index:
        return default
    val = mask.loc[sym]
    if pd.isna(val):
        return default
    return bool(val)


def _clean_group_label(raw: object, default: str) -> str:
    if raw is None or (not isinstance(raw, str) and bool(pd.isna(raw))):
        return default
    text = str(raw).strip()
    return text if text else default


def project_dual_group_weight_caps(
    raw_w: np.ndarray,
    selected: Sequence[str],
    industry_map: Mapping[str, str],
    cluster_map: Mapping[str, str] | None,
    max_single_weight: float,
    industry_cap: float,
    cluster_cap: float,
    unclustered_cap: float,
    *,
    default_industry: str = DEFAULT_INDUSTRY_LABEL,
    n_iters: int = 50,
) -> np.ndarray:
    """Iteratively project non-negative weights onto single-stock, industry, and cluster caps."""
    max_single_weight = require_float(max_single_weight, "max_single_weight", min_exclusive=0.0, max_value=1.0)
    industry_cap = require_float(industry_cap, "industry_cap", min_exclusive=0.0, max_value=1.0)
    cluster_cap = require_float(cluster_cap, "cluster_cap", min_exclusive=0.0, max_value=1.0)
    unclustered_cap = require_float(unclustered_cap, "unclustered_cap", min_exclusive=0.0, max_value=1.0)
    n_iters = require_int(n_iters, "n_iters", min_value=1)
    if len({str(s) for s in selected}) != len(selected):
        raise ValueError("selected contains duplicate symbol labels")
    reject_bool_numeric(raw_w, "raw_w")
    n = len(selected)
    arr = np.asarray(raw_w, dtype=np.float64).ravel()
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if arr.size != n:
        raise ValueError(f"raw_w length ({arr.size}) must match selected length ({n}).")

    w = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    max_w = float(np.max(w)) if w.size else 0.0
    if max_w > 1e100:
        w = w / max_w
    s = float(w.sum())
    if not math.isfinite(s) or s <= 1e-12:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w /= s

    eff_single = max(float(max_single_weight), 1.0 / n)

    ind_labels = [_clean_group_label(industry_map.get(sym, default_industry), default_industry) for sym in selected]
    ind_groups: dict[str, list[int]] = {}
    for i, lbl in enumerate(ind_labels):
        ind_groups.setdefault(lbl, []).append(i)
    ind_feasible = (industry_cap < 1.0) and (len(ind_groups) * industry_cap >= 1.0 - 1e-9)

    clu_labels: list[str] = []
    clu_groups: dict[str, list[int]] = {}
    clu_caps: dict[str, float] = {}
    clu_feasible = False
    if cluster_map is not None:
        clu_labels = [_clean_group_label(cluster_map.get(sym, UNCLUSTERED_LABEL), UNCLUSTERED_LABEL) for sym in selected]
        for i, cid in enumerate(clu_labels):
            clu_groups.setdefault(cid, []).append(i)
        clu_caps = {
            cid: (unclustered_cap if cid == UNCLUSTERED_LABEL else cluster_cap)
            for cid in clu_groups
        }
        clu_feasible = sum(clu_caps.values()) >= 1.0 - 1e-9

    eff_iters = max(n_iters, 50)
    joint_infeasible = False
    for _ in range(eff_iters):
        w = np.minimum(w, eff_single)

        if ind_feasible:
            for idxs in ind_groups.values():
                grp_sum = float(w[idxs].sum())
                if grp_sum > industry_cap and grp_sum > 1e-12:
                    w[idxs] *= industry_cap / grp_sum

        if clu_feasible:
            for cid, idxs in clu_groups.items():
                cap = clu_caps[cid]
                grp_sum = float(w[idxs].sum())
                if grp_sum > cap and grp_sum > 1e-12:
                    w[idxs] *= cap / grp_sum

        total = float(w.sum())
        if total <= 1e-12:
            return np.full(n, 1.0 / n, dtype=np.float64)

        rem = 1.0 - total
        if abs(rem) <= 1e-12:
            break

        if rem > 0.0:
            ind_totals = {k: float(w[v].sum()) for k, v in ind_groups.items()}
            clu_totals = {k: float(w[v].sum()) for k, v in clu_groups.items()} if clu_feasible else {}
            headroom = np.zeros(n, dtype=np.float64)
            for i in range(n):
                hr = max(0.0, eff_single - float(w[i]))
                if ind_feasible:
                    hr = min(hr, max(0.0, industry_cap - ind_totals[ind_labels[i]]))
                if clu_feasible:
                    hr = min(hr, max(0.0, clu_caps[clu_labels[i]] - clu_totals[clu_labels[i]]))
                headroom[i] = hr

            free_mask = headroom > 1e-12
            if np.any(free_mask):
                free_sum = float(w[free_mask].sum())
                if free_sum > 1e-12:
                    prop = rem * (w[free_mask] / free_sum)
                else:
                    prop = np.full(int(free_mask.sum()), rem / float(free_mask.sum()), dtype=np.float64)
                add = np.minimum(prop, headroom[free_mask])
                if float(add.sum()) <= 1e-15:
                    add = headroom[free_mask] * min(1.0, rem / max(float(headroom[free_mask].sum()), 1e-15))
                w[free_mask] += add
            else:
                joint_infeasible = True
                break
        else:
            w /= total

    # Final hard-cap clamp without scaling UP past feasible caps
    w = np.minimum(np.maximum(w, 0.0), eff_single)
    if ind_feasible:
        for idxs in ind_groups.values():
            grp_sum = float(w[idxs].sum())
            if grp_sum > industry_cap and grp_sum > 1e-12:
                w[idxs] *= industry_cap / grp_sum
    if clu_feasible:
        for cid, idxs in clu_groups.items():
            cap = clu_caps[cid]
            grp_sum = float(w[idxs].sum())
            if grp_sum > cap and grp_sum > 1e-12:
                w[idxs] *= cap / grp_sum

    total_final = float(w.sum())
    if total_final > 1.0 + 1e-12:
        w /= total_final
    elif joint_infeasible and total_final > 1e-12:
        # When industry x cluster intersection has zero remaining headroom (< 1.0),
        # keep weights strictly within all caps (residual stays in cash) rather than breaching caps.
        pass
    return w


def _compute_raw_weights(
    selected: Sequence[str],
    adj_scores: pd.Series,
    weighting_mode: WeightingMode,
    *,
    score_tilt: float = 1.2,
    total_mv_rmb: pd.Series | None = None,
) -> np.ndarray:
    n = len(selected)
    if weighting_mode == "sqrt_cap" and total_mv_rmb is not None:
        mvs = np.array(
            [
                max(float(total_mv_rmb.loc[sym]), 1e8)
                if (sym in total_mv_rmb.index and math.isfinite(float(total_mv_rmb.loc[sym])))
                else 1e9
                for sym in selected
            ],
            dtype=np.float64,
        )
        return np.sqrt(mvs)

    if weighting_mode == "score_tilt" and score_tilt > 0.0:
        vals = np.array(
            [
                float(adj_scores.loc[sym])
                if (sym in adj_scores.index and math.isfinite(float(adj_scores.loc[sym])))
                else 0.0
                for sym in selected
            ],
            dtype=np.float64,
        )
        min_val = float(np.min(vals))
        shifted = vals - min_val + 0.01 if min_val < 0.01 else vals
        max_sh = float(np.max(shifted)) if shifted.size > 0 else 0.0
        if max_sh > 1e100:
            shifted = shifted / max_sh
        mean_val = float(np.mean(shifted))
        scaled = shifted / (mean_val if mean_val > 1e-12 else 1.0)
        log_w = score_tilt * np.log(np.maximum(scaled, 1e-6))
        log_w = np.clip(log_w - float(np.max(log_w)), -500.0, 0.0)
        return np.exp(log_w)

    return np.full(n, 1.0 / n, dtype=np.float64)


def build_dual_cap_buffered_basket(
    scores: pd.Series,
    prev_holdings: Mapping[str, float] | None,
    industry_map: Mapping[str, str],
    *,
    cluster_map: Mapping[str, str] | None = None,
    cfg: DualCapBasketConfig | None = None,
    tradable_mask: pd.Series | None = None,
    limit_up_mask: pd.Series | None = None,
    limit_dn_mask: pd.Series | None = None,
    short_pv_scores: pd.Series | None = None,
    total_mv_rmb: pd.Series | None = None,
    overlay: ExecutionOverlay1d | None = None,
    upstream_veto_syms: Collection[str] | None = None,
) -> dict[str, float]:
    """Build a deterministic target basket fusing v9 dual-cap rules with v10 sell buffering."""
    c = cfg or DualCapBasketConfig()
    current = _sanitize_holdings(prev_holdings)
    held_set = set(current.keys())

    reject_bool_numeric(scores, "scores")
    if short_pv_scores is not None:
        reject_bool_numeric(short_pv_scores, "short_pv_scores")
    if total_mv_rmb is not None:
        reject_bool_numeric(total_mv_rmb, "total_mv_rmb")
    base_scores = require_unique_str_index(scores, "scores").astype(float)

    if overlay is not None and short_pv_scores is not None:
        adj_scores, vetoed_buys = overlay.adjust_buy_scores(
            base_alpha=base_scores,
            sf01_scores=short_pv_scores,
            existing_holdings=current,
        )
    else:
        adj_scores = base_scores
        vetoed_buys = set()
    if upstream_veto_syms:
        vetoed_buys = set(vetoed_buys) | {str(s) for s in upstream_veto_syms if str(s) not in held_set}

    finite_mask = np.isfinite(adj_scores.to_numpy(dtype=np.float64))
    valid = adj_scores.loc[finite_mask]
    n_univ = len(valid)
    if n_univ == 0 or c.top_k <= 0:
        if not current or (tradable_mask is None and limit_dn_mask is None):
            return {}
        tr_empty = (
            require_unique_str_index(tradable_mask, "tradable_mask")
            if tradable_mask is not None
            else None
        )
        ld_empty = (
            require_unique_str_index(limit_dn_mask, "limit_dn_mask")
            if limit_dn_mask is not None
            else None
        )
        forced_only = {
            sym: w
            for sym, w in current.items()
            if _flag(ld_empty, sym, default=False) or (not _flag(tr_empty, sym, default=True))
        }
        return forced_only

    ranked = sorted(
        [(str(sym), float(val)) for sym, val in valid.items()],
        key=lambda item: (-item[1], item[0]),
    )
    ranked_syms = [sym for sym, _ in ranked]
    rank_pos = {sym: idx for idx, sym in enumerate(ranked_syms)}
    eff_k = min(c.top_k, n_univ)

    enforce_cluster = cluster_map is not None
    max_per_ind = max(1, int(np.floor(eff_k * c.industry_cap + 1e-9))) if c.industry_cap < 1.0 else eff_k
    max_per_clu = max(1, int(np.floor(eff_k * c.cluster_cap + 1e-9))) if (enforce_cluster and c.cluster_cap < 1.0) else eff_k
    max_unclustered = max(1, int(np.floor(eff_k * c.unclustered_cap + 1e-9))) if (enforce_cluster and c.unclustered_cap < 1.0) else eff_k

    tr_mask = (
        require_unique_str_index(tradable_mask, "tradable_mask")
        if tradable_mask is not None
        else None
    )
    lu_mask = (
        require_unique_str_index(limit_up_mask, "limit_up_mask")
        if limit_up_mask is not None
        else None
    )
    ld_mask = (
        require_unique_str_index(limit_dn_mask, "limit_dn_mask")
        if limit_dn_mask is not None
        else None
    )
    mv_series = (
        require_unique_str_index(total_mv_rmb, "total_mv_rmb")
        if total_mv_rmb is not None
        else None
    )

    selected: list[str] = []
    sel_set: set[str] = set()
    ind_cnt: dict[str, int] = {}
    clu_cnt: dict[str, int] = {}

    def _clu_limit(clu: str) -> int:
        return max_unclustered if clu == UNCLUSTERED_LABEL else max_per_clu

    def _can_add(sym: str) -> bool:
        ind = _clean_group_label(industry_map.get(sym, c.default_industry), c.default_industry)
        if ind_cnt.get(ind, 0) >= max_per_ind:
            return False
        if enforce_cluster and cluster_map is not None:
            clu = _clean_group_label(cluster_map.get(sym, UNCLUSTERED_LABEL), UNCLUSTERED_LABEL)
            if clu_cnt.get(clu, 0) >= _clu_limit(clu):
                return False
        return True

    def _record(sym: str) -> None:
        if sym in sel_set:
            return
        selected.append(sym)
        sel_set.add(sym)
        ind = _clean_group_label(industry_map.get(sym, c.default_industry), c.default_industry)
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        if enforce_cluster and cluster_map is not None:
            clu = _clean_group_label(cluster_map.get(sym, UNCLUSTERED_LABEL), UNCLUSTERED_LABEL)
            clu_cnt[clu] = clu_cnt.get(clu, 0) + 1

    forced: list[str] = []
    kept: list[tuple[int, str]] = []
    buf_cut = max(eff_k, round(n_univ * c.sell_buffer_pct)) if c.sell_buffer_pct > 0.0 else 0

    for sym in sorted(held_set):
        is_tradable = _flag(tr_mask, sym, default=True)
        is_lim_dn = _flag(ld_mask, sym, default=False)
        if is_lim_dn or (not is_tradable):
            forced.append(sym)
        elif buf_cut > 0 and sym in rank_pos and rank_pos[sym] < buf_cut:
            kept.append((rank_pos[sym], sym))

    for sym in forced:
        _record(sym)

    kept.sort(key=lambda item: (item[0], item[1]))
    for _, sym in kept:
        if len(selected) >= eff_k:
            break
        if _can_add(sym):
            _record(sym)

    if c.max_rebalance_turnover is not None and held_set:
        min_keep = min(len(held_set), int(np.ceil(eff_k * (1.0 - c.max_rebalance_turnover))))
        if len(selected) < min_keep:
            rem_held = [
                (rank_pos.get(sym, n_univ + 1), sym)
                for sym in sorted(held_set)
                if sym not in sel_set
            ]
            rem_held.sort(key=lambda item: (item[0], item[1]))
            for _, sym in rem_held:
                if len(selected) >= min_keep or len(selected) >= eff_k:
                    break
                if _can_add(sym):
                    _record(sym)

    for sym in ranked_syms:
        if len(selected) >= eff_k:
            break
        if sym in sel_set or sym in vetoed_buys:
            continue
        if _flag(lu_mask, sym, default=False) or (not _flag(tr_mask, sym, default=True)):
            continue
        if _can_add(sym):
            _record(sym)

    if len(selected) < eff_k:
        for sym in ranked_syms:
            if len(selected) >= eff_k:
                break
            if sym in sel_set or sym in vetoed_buys:
                continue
            if _flag(lu_mask, sym, default=False) or (not _flag(tr_mask, sym, default=True)):
                continue
            _record(sym)

    if not selected:
        return {}

    raw_w = _compute_raw_weights(
        selected=selected,
        adj_scores=adj_scores,
        weighting_mode=c.weighting_mode,
        score_tilt=c.score_tilt,
        total_mv_rmb=mv_series,
    )

    if c.enforce_weight_caps:
        final_w = project_dual_group_weight_caps(
            raw_w=raw_w,
            selected=selected,
            industry_map=industry_map,
            cluster_map=cluster_map,
            max_single_weight=c.max_single_weight,
            industry_cap=c.industry_cap,
            cluster_cap=c.cluster_cap,
            unclustered_cap=c.unclustered_cap,
            default_industry=c.default_industry,
        )
    else:
        eff_max_w = max(c.max_single_weight, 1.0 / len(selected))
        final_w = np.where(np.isfinite(raw_w) & (raw_w > 0.0), raw_w, 0.0)
        tot = float(final_w.sum())
        final_w = np.full(len(selected), 1.0 / len(selected), dtype=np.float64) if tot <= 1e-12 else final_w / tot
        capped_mask = np.zeros(len(selected), dtype=bool)
        for _ in range(len(selected) + 2):
            over = (~capped_mask) & (final_w > eff_max_w + 1e-15)
            if not np.any(over):
                break
            capped_mask |= over
            final_w[capped_mask] = eff_max_w
            rem_w = max(0.0, 1.0 - float(final_w[capped_mask].sum()))
            uncapped = ~capped_mask
            if not np.any(uncapped):
                break
            u_sum = float(final_w[uncapped].sum())
            if u_sum > 1e-15:
                final_w[uncapped] *= rem_w / u_sum
            else:
                final_w[uncapped] = rem_w / float(uncapped.sum())
        final_w = np.minimum(np.maximum(final_w, 0.0), eff_max_w)

    return {sym: float(final_w[i]) for i, sym in enumerate(selected) if float(final_w[i]) > 1e-12}


__all__ = [
    "DEFAULT_INDUSTRY_LABEL",
    "DualCapBasketConfig",
    "WeightingMode",
    "build_dual_cap_buffered_basket",
    "half_life_sell_buffer_pct",
    "project_dual_group_weight_caps",
]
