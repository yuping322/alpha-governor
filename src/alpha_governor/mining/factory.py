"""Fixed-methodology batch Factor x Pool mining factory (v9.2).

Enforces a fixed, strict-PIT, zero-RNG anti-overfitting funnel across variable
candidate factors and variable stock pools:
  1. Non-overlapping H-day rebalance grid (default H=20d)
  2. Cross-sectional Spearman Rank IC, ICIR, Newey-West t-stat
  3. Causal direction orientation (fixed hint or H1-only sign, zero H2 peeking)
  4. H1 / H2 sign consistency & LOYO calendar-year stability
  5. Daily cross-sectional rank autocorrelation half-life
  6. Top-quintile vs pool equal-weight net excess CAGR & turnover after cost
  7. Max |corr| orthogonality against existing 8-factor v9.1 core
  8. Deterministic circular-shift placebo p-value (zero RNG)
  9. Per-pool greedy pairwise orthogonal deduplication & breakthrough tiering
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from alpha_governor.evaluation.admission import _deterministic_circular_shift_placebo

from .candidate_bank import (
    CANDIDATE_SPEC_MAP,
    MarketDataBundle,
    compute_candidate_factors,
    compute_v91_core_factors,
)
from .pool_matrix import PoolDefinition


@dataclass(frozen=True)
class MiningConfig:
    """Fixed anti-overfitting methodology parameters for batch mining."""

    horizon_days: int = 20
    warmup_days: int = 60
    min_cross_section: int = 25
    min_rebalance_periods: int = 10
    min_abs_ic: float = 0.015
    min_icir: float = 0.20
    min_nw_tstat: float = 1.65
    min_half_life_days: float = 4.0
    max_corr_with_core: float = 0.65
    max_pairwise_corr: float = 0.70
    max_placebo_p: float = 0.05
    placebo_shifts: int = 25
    require_h1_h2_same_sign: bool = True
    min_loyo_positive_ratio: float = 0.60
    allow_h1_sign_orientation: bool = True
    one_way_cost_bps: float = 15.5
    specialist_ic_lift: float = 0.010


@dataclass(frozen=True)
class FactorPoolScore:
    """Evaluation record for one (factor_id, pool_id) pair under the fixed funnel."""

    factor_id: str
    family: str
    pool_id: str
    pool_type: str
    direction: int
    n_periods: int
    avg_cross_section: float
    mean_ic: float
    icir: float
    nw_tstat: float
    h1_ic: float
    h2_ic: float
    h1_h2_same_sign: bool
    loyo_pos_years: int
    loyo_total_years: int
    loyo_pos_ratio: float
    half_life_days: float
    top_q_net_excess_cagr: float
    top_q_ann_turnover: float
    max_abs_corr_core: float
    most_corr_core_factor: str
    placebo_p_value: float
    passed_individual: bool
    selected_after_dedup: bool
    breakthrough_tier: str
    reject_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reject_reasons"] = list(self.reject_reasons)
        return d


@dataclass
class MiningReport:
    """Complete output of a batch Factor x Pool mining run."""

    config: MiningConfig
    scores: list[FactorPoolScore]
    skipped_factors: dict[str, str]
    n_dates: int
    n_symbols: int
    start_date: str
    end_date: str

    def to_dataframe(self) -> pd.DataFrame:
        if not self.scores:
            return pd.DataFrame()
        df = pd.DataFrame([s.to_dict() for s in self.scores])
        df["reject_reasons"] = df["reject_reasons"].apply(lambda x: ";".join(x) if isinstance(x, list) else str(x))
        return df

    def winners_dataframe(self) -> pd.DataFrame:
        df = self.to_dataframe()
        if df.empty:
            return df
        return df[df["selected_after_dedup"]].sort_values(
            ["breakthrough_tier", "icir", "mean_ic"],
            ascending=[True, False, False],
        ).reset_index(drop=True)

    def to_markdown(self, top_n: int = 25) -> str:
        df = self.to_dataframe()
        winners = self.winners_dataframe()
        lines = [
            "# Alpha-Governor v9.2 Batch Factor Mining Report",
            "",
            f"- **Date Range**: `{self.start_date}` ~ `{self.end_date}` ({self.n_dates} trading days, {self.n_symbols} symbols)",
            f"- **Fixed Methodology**: H={self.config.horizon_days}d non-overlapping, "
            f"IC >= {self.config.min_abs_ic:.3f}, ICIR >= {self.config.min_icir:.2f}, "
            f"NW-t >= {self.config.min_nw_tstat:.2f}, H1/H2 same-sign={self.config.require_h1_h2_same_sign}, "
            f"LOYO >= {self.config.min_loyo_positive_ratio:.0%}, HalfLife >= {self.config.min_half_life_days:.1f}d, "
            f"|CorrCore| <= {self.config.max_corr_with_core:.2f}, Placebo p <= {self.config.max_placebo_p:.2f}",
            f"- **Total (Factor x Pool) Evaluated**: {len(self.scores)} | **Breakthrough Winners (Deduped)**: {len(winners)}",
        ]
        if self.skipped_factors:
            lines.append(f"- **Skipped Candidate Factors (missing optional tables)**: {len(self.skipped_factors)}")
        lines.append("")
        lines.append("## Breakthrough Winners (Post-Deduplication)")
        lines.append("")
        if winners.empty:
            lines.append("_No candidate factor cleared all hard redlines on this dataset._")
        else:
            cols = [
                "breakthrough_tier",
                "pool_id",
                "factor_id",
                "family",
                "direction",
                "mean_ic",
                "icir",
                "nw_tstat",
                "h1_ic",
                "h2_ic",
                "loyo_pos_ratio",
                "half_life_days",
                "top_q_net_excess_cagr",
                "max_abs_corr_core",
                "placebo_p_value",
            ]
            sub = winners[cols].head(top_n)
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
            for _, r in sub.iterrows():
                lines.append(
                    f"| {r['breakthrough_tier']} | {r['pool_id']} | {r['factor_id']} | {r['family']} | "
                    f"{int(r['direction']):+d} | {r['mean_ic']:+.4f} | {r['icir']:+.3f} | {r['nw_tstat']:+.2f} | "
                    f"{r['h1_ic']:+.4f} | {r['h2_ic']:+.4f} | {r['loyo_pos_ratio']:.0%} | {r['half_life_days']:.1f} | "
                    f"{r['top_q_net_excess_cagr']:+.2%} | {r['max_abs_corr_core']:.3f} | {r['placebo_p_value']:.3f} |"
                )

        if not df.empty:
            lines.append("")
            lines.append("## Top Near-Misses / Pool Summary")
            lines.append("")
            by_pool = (
                df.groupby("pool_id", sort=True)
                .agg(
                    evaluated=("factor_id", "count"),
                    passed_raw=("passed_individual", "sum"),
                    winners_dedup=("selected_after_dedup", "sum"),
                    best_ic=("mean_ic", "max"),
                    best_icir=("icir", "max"),
                )
                .reset_index()
            )
            lines.append("| pool_id | evaluated | passed_raw | winners_dedup | best_ic | best_icir |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for _, r in by_pool.iterrows():
                lines.append(
                    f"| {r['pool_id']} | {int(r['evaluated'])} | {int(r['passed_raw'])} | "
                    f"{int(r['winners_dedup'])} | {r['best_ic']:+.4f} | {r['best_icir']:+.3f} |"
                )

        return "\n".join(lines) + "\n"

    def save_artifacts(self, out_dir: str) -> dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        matrix_path = os.path.join(out_dir, "factor_pool_matrix.csv")
        winners_path = os.path.join(out_dir, "breakthrough_winners.csv")
        summary_path = os.path.join(out_dir, "mining_summary.json")
        md_path = os.path.join(out_dir, "mining_report.md")

        self.to_dataframe().to_csv(matrix_path, index=False)
        self.winners_dataframe().to_csv(winners_path, index=False)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())

        summary_obj = {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "n_dates": self.n_dates,
            "n_symbols": self.n_symbols,
            "config": asdict(self.config),
            "n_evaluated": len(self.scores),
            "n_winners": int(sum(1 for s in self.scores if s.selected_after_dedup)),
            "skipped_factors": dict(self.skipped_factors),
            "winners": [s.to_dict() for s in self.scores if s.selected_after_dedup],
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_obj, f, indent=2, ensure_ascii=False)

        return {
            "matrix_csv": matrix_path,
            "winners_csv": winners_path,
            "summary_json": summary_path,
            "report_md": md_path,
        }


def _safe_row_spearman(x: np.ndarray, y: np.ndarray, min_obs: int) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < min_obs:
        return float("nan")
    xv = x[m]
    yv = y[m]
    if np.ptp(xv) <= 1e-12 or np.ptp(yv) <= 1e-12:
        return float("nan")
    xr = pd.Series(xv).rank(method="average").to_numpy(dtype=np.float64)
    yr = pd.Series(yv).rank(method="average").to_numpy(dtype=np.float64)
    xc = xr - xr.mean()
    yc = yr - yr.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(xc, yc) / denom)


def _newey_west_tstat(series: np.ndarray, max_lag: int = 1) -> float:
    x = series[np.isfinite(series)]
    n = len(x)
    if n < 4:
        return 0.0
    mean = float(np.mean(x))
    xc = x - mean
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(xc[lag:], xc[:-lag]) / n)
        var += 2.0 * w * cov
    if var <= 1e-14:
        return 0.0
    se = np.sqrt(var / n)
    return float(mean / se)


def _fast_half_life_wide(panel: pd.DataFrame, max_samples: int = 220, min_obs: int = 15) -> float:
    """Fast deterministic lag-1 cross-sectional Spearman half-life on a wide panel."""
    if panel.shape[0] < 3 or panel.shape[1] < min_obs:
        return 0.0
    arr = panel.to_numpy(dtype=np.float64)
    n_rows = arr.shape[0]
    if n_rows - 1 > max_samples:
        idx = np.linspace(1, n_rows - 1, max_samples, dtype=int)
    else:
        idx = np.arange(1, n_rows, dtype=int)
    rhos: list[float] = []
    for i in idx:
        r = _safe_row_spearman(arr[i - 1], arr[i], min_obs=min_obs)
        if np.isfinite(r):
            rhos.append(r)
    if not rhos:
        return 0.0
    rho1 = float(np.mean(rhos))
    if rho1 <= 0.0:
        return 0.0
    if rho1 >= 0.999:
        return 100.0
    return float(np.clip(-np.log(2.0) / np.log(rho1), 0.0, 100.0))


def _mean_cross_sectional_corr(a: pd.DataFrame, b: pd.DataFrame, min_obs: int = 15) -> float:
    a_arr = a.to_numpy(dtype=np.float64)
    b_arr = b.to_numpy(dtype=np.float64)
    corrs: list[float] = []
    for i in range(a_arr.shape[0]):
        r = _safe_row_spearman(a_arr[i], b_arr[i], min_obs=min_obs)
        if np.isfinite(r):
            corrs.append(r)
    if not corrs:
        return 0.0
    return float(np.mean(corrs))


def _top_quintile_net_excess(
    oriented_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
    horizon_days: int,
    one_way_cost_bps: float,
    min_obs: int,
) -> tuple[float, float]:
    """Compute top-quintile vs pool equal-weight net annualized excess return and turnover."""
    prev_weights: dict[str, float] = {}
    net_excess_list: list[float] = []
    turnovers: list[float] = []
    cost_rate = one_way_cost_bps / 10_000.0
    cols = list(oriented_panel.columns)

    for dt in oriented_panel.index:
        s_row = oriented_panel.loc[dt].to_numpy(dtype=np.float64)
        r_row = fwd_ret_panel.loc[dt].to_numpy(dtype=np.float64)
        valid = np.isfinite(s_row) & np.isfinite(r_row)
        if int(valid.sum()) < min_obs:
            continue
        v_scores = s_row[valid]
        v_rets = r_row[valid]
        v_cols = [cols[j] for j, ok in enumerate(valid) if ok]

        q80 = float(np.quantile(v_scores, 0.80))
        top_idx = [k for k, sc in enumerate(v_scores) if sc >= q80]
        if not top_idx:
            continue
        w_each = 1.0 / len(top_idx)
        cur_weights = {v_cols[k]: w_each for k in top_idx}

        if prev_weights:
            all_k = set(prev_weights.keys()) | set(cur_weights.keys())
            one_way_to = 0.5 * sum(abs(cur_weights.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_k)
        else:
            one_way_to = 1.0
        prev_weights = cur_weights
        turnovers.append(one_way_to)

        top_ret = float(np.mean([v_rets[k] for k in top_idx]))
        ew_ret = float(np.mean(v_rets))
        net_excess = (top_ret - 2.0 * one_way_to * cost_rate) - ew_ret
        net_excess_list.append(net_excess)

    if not net_excess_list:
        return 0.0, 0.0
    periods_per_year = 252.0 / max(1, horizon_days)
    arr = np.clip(np.asarray(net_excess_list, dtype=np.float64), -0.95, 5.0)
    cagr_excess = float(np.prod(1.0 + arr) ** (periods_per_year / len(arr)) - 1.0)
    ann_to = float(np.mean(turnovers) * periods_per_year)
    return cagr_excess, ann_to


class FactorMiningFactory:
    """Fixed-methodology batch mining engine across variable factors & variable pools."""

    def __init__(self, config: MiningConfig | None = None) -> None:
        self.cfg = config or MiningConfig()

    def run(
        self,
        bundle: MarketDataBundle,
        pools: Mapping[str, PoolDefinition],
        candidates: Mapping[str, pd.DataFrame] | None = None,
        core_factors: Mapping[str, pd.DataFrame] | None = None,
        skipped_factors: Mapping[str, str] | None = None,
    ) -> MiningReport:
        """Evaluate every (candidate_factor x pool) pair under the fixed PIT funnel."""
        if candidates is None:
            computed_cands, computed_skipped = compute_candidate_factors(bundle)
            candidates = computed_cands
            skipped_map = dict(computed_skipped)
        else:
            skipped_map = dict(skipped_factors or {})

        if core_factors is None:
            core_factors = compute_v91_core_factors(bundle)

        dates = bundle.close.index
        symbols = list(bundle.close.columns)
        h = self.cfg.horizon_days

        # Forward H-day simple returns (strictly for evaluation at rebalance date t)
        fwd_ret_full = bundle.close.shift(-h) / bundle.close - 1.0

        # Non-overlapping rebalance date grid starting after warmup
        start_i = min(max(0, self.cfg.warmup_days), max(0, len(dates) - h - 1))
        reb_idx = list(range(start_i, max(0, len(dates) - h), h))
        reb_dates = dates[reb_idx]

        raw_scores: list[FactorPoolScore] = []
        # Store masked rebalance panels for post-pass pairwise deduplication
        masked_reb_panels: dict[tuple[str, str], pd.DataFrame] = {}

        for pool_id, pool_def in pools.items():
            pool_mask_full = pool_def.mask.reindex(index=dates, columns=symbols).fillna(False).astype(bool)
            pool_mask_reb = pool_mask_full.loc[reb_dates]
            fwd_reb = fwd_ret_full.loc[reb_dates].where(pool_mask_reb)

            # Pre-mask core factors on this pool's rebalance grid
            core_reb: dict[str, pd.DataFrame] = {}
            for cf_id, cf_df in core_factors.items():
                core_reb[cf_id] = cf_df.reindex(index=reb_dates, columns=symbols).where(pool_mask_reb)

            for fid, f_full in candidates.items():
                spec = CANDIDATE_SPEC_MAP.get(fid)
                family = spec.family if spec is not None else "CUSTOM"
                hint_dir = spec.direction_hint if spec is not None else 1

                f_aligned_full = f_full.reindex(index=dates, columns=symbols)
                f_reb = f_aligned_full.loc[reb_dates].where(pool_mask_reb)

                # Compute raw per-period Rank IC series
                ic_vals: list[float] = []
                ic_dates: list[pd.Timestamp] = []
                cs_counts: list[int] = []
                f_arr = f_reb.to_numpy(dtype=np.float64)
                r_arr = fwd_reb.to_numpy(dtype=np.float64)
                for k in range(len(reb_dates)):
                    valid_n = int((np.isfinite(f_arr[k]) & np.isfinite(r_arr[k])).sum())
                    ic_k = _safe_row_spearman(f_arr[k], r_arr[k], min_obs=self.cfg.min_cross_section)
                    if np.isfinite(ic_k):
                        ic_vals.append(ic_k)
                        ic_dates.append(pd.Timestamp(reb_dates[k]))
                        cs_counts.append(valid_n)

                n_periods = len(ic_vals)
                avg_cs = float(np.mean(cs_counts)) if cs_counts else 0.0

                if n_periods < 4:
                    raw_scores.append(
                        FactorPoolScore(
                            factor_id=fid,
                            family=family,
                            pool_id=pool_id,
                            pool_type=pool_def.pool_type,
                            direction=hint_dir,
                            n_periods=n_periods,
                            avg_cross_section=avg_cs,
                            mean_ic=0.0,
                            icir=0.0,
                            nw_tstat=0.0,
                            h1_ic=0.0,
                            h2_ic=0.0,
                            h1_h2_same_sign=False,
                            loyo_pos_years=0,
                            loyo_total_years=0,
                            loyo_pos_ratio=0.0,
                            half_life_days=0.0,
                            top_q_net_excess_cagr=0.0,
                            top_q_ann_turnover=0.0,
                            max_abs_corr_core=0.0,
                            most_corr_core_factor="",
                            placebo_p_value=1.0,
                            passed_individual=False,
                            selected_after_dedup=False,
                            breakthrough_tier="REJECTED",
                            reject_reasons=(f"insufficient_periods:{n_periods}<{self.cfg.min_rebalance_periods}",),
                        )
                    )
                    continue

                raw_ic_arr = np.asarray(ic_vals, dtype=np.float64)
                mid = n_periods // 2
                raw_h1 = float(np.mean(raw_ic_arr[:mid]))
                # Strict zero-H2-peeking orientation: use H1 sign if enabled, else spec hint
                if self.cfg.allow_h1_sign_orientation and abs(raw_h1) > 1e-12:
                    direction = 1 if raw_h1 >= 0.0 else -1
                else:
                    direction = int(hint_dir)

                oriented_ic = raw_ic_arr * float(direction)
                mean_ic = float(np.mean(oriented_ic))
                ic_std = float(np.std(oriented_ic, ddof=1)) if n_periods > 1 else 0.0
                icir = (mean_ic / ic_std) if ic_std > 1e-12 else 0.0
                nw_t = _newey_west_tstat(oriented_ic, max_lag=1)

                h1_ic = float(np.mean(oriented_ic[:mid]))
                h2_ic = float(np.mean(oriented_ic[mid:]))
                h1_h2_same_sign = bool((h1_ic > 0.0) and (h2_ic > 0.0))

                # LOYO calendar-year stability
                ic_s = pd.Series(oriented_ic, index=pd.DatetimeIndex(ic_dates))
                by_yr = ic_s.groupby(ic_s.index.year).mean()
                loyo_total = len(by_yr)
                loyo_pos = int((by_yr > 0.0).sum())
                loyo_ratio = float(loyo_pos / loyo_total) if loyo_total > 0 else 0.0

                # Daily half-life inside this pool
                f_masked_daily = f_aligned_full.where(pool_mask_full)
                half_life = _fast_half_life_wide(f_masked_daily, min_obs=max(10, self.cfg.min_cross_section // 2))

                # Top-quintile net excess return & turnover
                oriented_reb = f_reb * float(direction)
                net_cagr_ex, ann_to = _top_quintile_net_excess(
                    oriented_panel=oriented_reb,
                    fwd_ret_panel=fwd_reb,
                    horizon_days=h,
                    one_way_cost_bps=self.cfg.one_way_cost_bps,
                    min_obs=self.cfg.min_cross_section,
                )

                # Max |corr| vs 8-factor v9.1 core on this pool
                max_corr = 0.0
                most_corr_name = ""
                for cf_id, cf_panel in core_reb.items():
                    c_val = abs(_mean_cross_sectional_corr(oriented_reb, cf_panel, min_obs=max(10, self.cfg.min_cross_section // 2)))
                    if c_val > max_corr:
                        max_corr = c_val
                        most_corr_name = cf_id

                # Deterministic circular-shift placebo p-value (only run if IC > 0 and enough periods)
                if mean_ic > 0.0 and n_periods >= 12:
                    c_stacked = oriented_reb.stack()
                    r_stacked = fwd_reb.stack()
                    c_stacked.index.names = ["date", "symbol"]
                    r_stacked.index.names = ["date", "symbol"]
                    placebo_p = _deterministic_circular_shift_placebo(
                        candidate_series=c_stacked,
                        forward_returns=r_stacked,
                        obs_abs_ic=abs(mean_ic),
                        n_shifts=self.cfg.placebo_shifts,
                    )
                else:
                    placebo_p = 1.0

                reasons: list[str] = []
                if n_periods < self.cfg.min_rebalance_periods:
                    reasons.append(f"periods:{n_periods}<{self.cfg.min_rebalance_periods}")
                if mean_ic < self.cfg.min_abs_ic:
                    reasons.append(f"ic:{mean_ic:.4f}<{self.cfg.min_abs_ic:.3f}")
                if icir < self.cfg.min_icir:
                    reasons.append(f"icir:{icir:.3f}<{self.cfg.min_icir:.2f}")
                if nw_t < self.cfg.min_nw_tstat:
                    reasons.append(f"nw_t:{nw_t:.2f}<{self.cfg.min_nw_tstat:.2f}")
                if self.cfg.require_h1_h2_same_sign and not h1_h2_same_sign:
                    reasons.append(f"h1_h2_flip:{h1_ic:+.4f}/{h2_ic:+.4f}")
                if loyo_ratio < self.cfg.min_loyo_positive_ratio:
                    reasons.append(f"loyo:{loyo_pos}/{loyo_total}<{self.cfg.min_loyo_positive_ratio:.0%}")
                if half_life < self.cfg.min_half_life_days:
                    reasons.append(f"half_life:{half_life:.1f}d<{self.cfg.min_half_life_days:.1f}d")
                if max_corr > self.cfg.max_corr_with_core:
                    reasons.append(f"corr_core:{max_corr:.2f}({most_corr_name})>{self.cfg.max_corr_with_core:.2f}")
                if placebo_p > self.cfg.max_placebo_p:
                    reasons.append(f"placebo_p:{placebo_p:.3f}>{self.cfg.max_placebo_p:.2f}")

                passed = len(reasons) == 0
                if passed:
                    masked_reb_panels[(pool_id, fid)] = oriented_reb

                raw_scores.append(
                    FactorPoolScore(
                        factor_id=fid,
                        family=family,
                        pool_id=pool_id,
                        pool_type=pool_def.pool_type,
                        direction=direction,
                        n_periods=n_periods,
                        avg_cross_section=avg_cs,
                        mean_ic=mean_ic,
                        icir=icir,
                        nw_tstat=nw_t,
                        h1_ic=h1_ic,
                        h2_ic=h2_ic,
                        h1_h2_same_sign=h1_h2_same_sign,
                        loyo_pos_years=loyo_pos,
                        loyo_total_years=loyo_total,
                        loyo_pos_ratio=loyo_ratio,
                        half_life_days=half_life,
                        top_q_net_excess_cagr=net_cagr_ex,
                        top_q_ann_turnover=ann_to,
                        max_abs_corr_core=max_corr,
                        most_corr_core_factor=most_corr_name,
                        placebo_p_value=placebo_p,
                        passed_individual=passed,
                        selected_after_dedup=False,
                        breakthrough_tier="REJECTED",
                        reject_reasons=tuple(reasons),
                    )
                )

        # Per-pool greedy orthogonal deduplication among passing factors
        selected_keys: set[tuple[str, str]] = set()
        redundant_map: dict[tuple[str, str], str] = {}

        for pool_id in pools.keys():
            pool_pass = [s for s in raw_scores if s.pool_id == pool_id and s.passed_individual]
            # Sort deterministically by composite score then factor_id
            pool_pass.sort(
                key=lambda s: (-(s.icir * (1.0 - 0.5 * s.max_abs_corr_core)), -s.mean_ic, s.factor_id)
            )
            chosen: list[str] = []
            for s in pool_pass:
                panel_i = masked_reb_panels[(pool_id, s.factor_id)]
                dup_of = ""
                for prev_fid in chosen:
                    panel_j = masked_reb_panels[(pool_id, prev_fid)]
                    c_ij = abs(_mean_cross_sectional_corr(panel_i, panel_j, min_obs=max(10, self.cfg.min_cross_section // 2)))
                    if c_ij > self.cfg.max_pairwise_corr:
                        dup_of = f"pairwise_dup:{prev_fid}({c_ij:.2f})"
                        break
                if dup_of:
                    redundant_map[(pool_id, s.factor_id)] = dup_of
                else:
                    chosen.append(s.factor_id)
                    selected_keys.add((pool_id, s.factor_id))

        # Reference broad-pool IC per factor for specialist breakthrough classification
        broad_ic_by_factor: dict[str, float] = {}
        broad_passed_factors: set[str] = set()
        for s in raw_scores:
            if s.pool_type == "BROAD":
                prev = broad_ic_by_factor.get(s.factor_id, -1.0)
                if s.mean_ic > prev:
                    broad_ic_by_factor[s.factor_id] = s.mean_ic
                if (s.pool_id, s.factor_id) in selected_keys:
                    broad_passed_factors.add(s.factor_id)

        final_scores: list[FactorPoolScore] = []
        for s in raw_scores:
            key = (s.pool_id, s.factor_id)
            if key in selected_keys:
                if s.pool_type == "BROAD":
                    tier = "TIER1_BREAKTHROUGH"
                else:
                    broad_ic = broad_ic_by_factor.get(s.factor_id, 0.0)
                    if (s.factor_id not in broad_passed_factors) or (s.mean_ic >= broad_ic + self.cfg.specialist_ic_lift):
                        tier = "TIER2_POOL_SPECIALIST"
                    else:
                        tier = "TIER1_BREAKTHROUGH"
                final_scores.append(
                    FactorPoolScore(
                        **{**asdict(s), "selected_after_dedup": True, "breakthrough_tier": tier, "reject_reasons": ()}
                    )
                )
            elif key in redundant_map:
                final_scores.append(
                    FactorPoolScore(
                        **{
                            **asdict(s),
                            "selected_after_dedup": False,
                            "breakthrough_tier": "TIER2_REDUNDANT",
                            "reject_reasons": (redundant_map[key],),
                        }
                    )
                )
            else:
                final_scores.append(s)

        return MiningReport(
            config=self.cfg,
            scores=final_scores,
            skipped_factors=skipped_map,
            n_dates=len(dates),
            n_symbols=len(symbols),
            start_date=str(pd.Timestamp(dates[0]).date()) if len(dates) else "",
            end_date=str(pd.Timestamp(dates[-1]).date()) if len(dates) else "",
        )
