#!/usr/bin/env python3
"""Run B0 / E1 / E2 / E3 ablation for Alpha-Governor v9 on real ZZ800 Parquet or synthetic data.

Usage:
    python3 scripts/run_v9_ablation.py --data-dir /path/to/fulla_parquets
    python3 scripts/run_v9_ablation.py --demo
"""

from __future__ import annotations

import argparse
import glob
import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_governor.allocator.v9_cluster_governor import (
    ClusterAwareGovernorV9,
    V9ExecutionConfig,
    V9GovernorConfig,
    build_buffered_weights_v9,
    compute_aligned_factor_excess,
)
from alpha_governor.clustering.stock_cluster import (
    META_HIGH_VOL,
    META_LOW_VOL,
    DeterministicStockClusterer,
    StockClusterConfig,
)
from alpha_governor.evaluation.crowding import (
    CrowdingConfig,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)

FACTOR_IDS = [
    "ep_ttm",
    "bp_val",
    "div_yield",
    "low_vol_20d",
    "low_to_20d",
    "smooth_mom_60d",
    "rev_20d",
    "pv_corr_20d",
]

FAMILY_MAP = {
    "ep_ttm": "VALUE",
    "bp_val": "VALUE",
    "div_yield": "DEFENSE",
    "low_vol_20d": "DEFENSE",
    "low_to_20d": "LIQUIDITY",
    "smooth_mom_60d": "PV_TREND",
    "rev_20d": "PV_TREND",
    "pv_corr_20d": "PV_TREND",
}


@dataclass(frozen=True)
class AblationArm:
    name: str
    cluster_blend: float
    cluster_cap: float
    use_crowding_discount: bool
    use_meta_cluster_weights: bool


ARMS = [
    AblationArm("B0_v81_baseline", cluster_blend=0.0, cluster_cap=1.00, use_crowding_discount=False, use_meta_cluster_weights=False),
    AblationArm("E1_v9_ward_cap35", cluster_blend=0.0, cluster_cap=0.35, use_crowding_discount=False, use_meta_cluster_weights=False),
    AblationArm("E1b_v9_ward_blend25_cap35", cluster_blend=0.25, cluster_cap=0.35, use_crowding_discount=False, use_meta_cluster_weights=False),
    AblationArm("E2_v9_ward_blend25_crowding", cluster_blend=0.25, cluster_cap=0.35, use_crowding_discount=True, use_meta_cluster_weights=False),
    AblationArm("E3_v9_ward_blend25_meta", cluster_blend=0.25, cluster_cap=0.35, use_crowding_discount=False, use_meta_cluster_weights=True),
]


def load_zz800_parquet_dataset(data_dir: str) -> dict[str, object]:
    """Load real ZZ800 PIT universe, QFQ returns, daily basic fields, and industries."""
    iw = pd.read_parquet(os.path.join(data_dir, "index_weight.parquet"))
    iw["date"] = pd.to_datetime(iw["date"])
    zz800_iw = iw[iw["index_code"].isin(["000300.SH", "000905.SH"])][["date", "symbol"]].drop_duplicates()
    zz800_syms = sorted(zz800_iw["symbol"].astype(str).unique().tolist())
    zz800_set = set(zz800_syms)

    # PIT monthly membership lookup
    pit_members: dict[pd.Timestamp, set[str]] = {}
    for d, grp in zz800_iw.groupby("date"):
        pit_members[pd.Timestamp(d)] = set(grp["symbol"].astype(str))
    pit_dates = sorted(pit_members.keys())

    # Industry map
    sinfo = pd.read_parquet(os.path.join(data_dir, "stock_info.parquet"))
    industry_map = dict(zip(sinfo["symbol"].astype(str), sinfo["industry"].fillna("UNKNOWN").astype(str)))

    # Load sd (daily OHLCV) filtered to ZZ800
    sd_parts = []
    for path in sorted(glob.glob(os.path.join(data_dir, "sd_*.parquet"))):
        df = pd.read_parquet(path, columns=["symbol", "date", "close", "volume", "amount"])
        df = df[df["symbol"].isin(zz800_set)]
        if not df.empty:
            sd_parts.append(df)
    sd = pd.concat(sd_parts, ignore_index=True)
    sd["date"] = pd.to_datetime(sd["date"])
    sd = sd.drop_duplicates(subset=["date", "symbol"]).sort_values(["date", "symbol"])

    # Load adj_factor for QFQ close
    adj_parts = []
    for path in sorted(glob.glob(os.path.join(data_dir, "adj_*.parquet"))):
        df = pd.read_parquet(path, columns=["symbol", "date", "adj_factor"])
        df = df[df["symbol"].isin(zz800_set)]
        if not df.empty:
            adj_parts.append(df)
    adj = pd.concat(adj_parts, ignore_index=True)
    adj["date"] = pd.to_datetime(adj["date"])
    adj = adj.drop_duplicates(subset=["date", "symbol"])

    sd = sd.merge(adj, on=["date", "symbol"], how="left")
    sd["adj_factor"] = sd.groupby("symbol")["adj_factor"].ffill().fillna(1.0)
    sd["qfq_close"] = sd["close"].astype(np.float64) * sd["adj_factor"].astype(np.float64)

    # Load sv (daily basic) filtered to ZZ800 (supports both Tushare and JQ historical schemas)
    import pyarrow.parquet as pq
    sv_parts = []
    for path in sorted(glob.glob(os.path.join(data_dir, "sv_*.parquet"))):
        avail = set(pq.read_schema(path).names)
        want = [c for c in ["symbol", "date", "turnover_rate", "turnover_ratio", "pe_ttm", "pb_ratio", "dv_ttm", "total_mv", "market_cap"] if c in avail]
        df = pd.read_parquet(path, columns=want)
        df = df[df["symbol"].isin(zz800_set)].copy()
        if df.empty:
            continue
        if "turnover_rate" not in df.columns and "turnover_ratio" in df.columns:
            df["turnover_rate"] = df["turnover_ratio"]
        if "total_mv" not in df.columns and "market_cap" in df.columns:
            mv = df["market_cap"].astype(np.float64)
            if float(np.nanmedian(mv)) > 1e8:
                mv = mv / 1e4
            df["total_mv"] = mv
        sv_parts.append(df[["symbol", "date", "turnover_rate", "pe_ttm", "pb_ratio", "dv_ttm", "total_mv"]])
    sv = pd.concat(sv_parts, ignore_index=True)
    sv["date"] = pd.to_datetime(sv["date"])
    sv = sv.drop_duplicates(subset=["date", "symbol"])

    close_w = sd.pivot(index="date", columns="symbol", values="qfq_close").sort_index()
    ret_w = close_w.pct_change(fill_method=None)
    amt_w = sd.pivot(index="date", columns="symbol", values="amount").reindex(index=close_w.index, columns=close_w.columns)
    # Tushare amount is in thousands of RMB if median < 1e6, detect automatically
    med_amt = float(np.nanmedian(amt_w.to_numpy(dtype=np.float64)))
    amt_scale = 1000.0 if med_amt < 1e7 else 1.0
    adv20_rmb = (amt_w * amt_scale).rolling(20, min_periods=10).mean()

    to_w = sv.pivot(index="date", columns="symbol", values="turnover_rate").reindex(index=close_w.index, columns=close_w.columns)
    pe_w = sv.pivot(index="date", columns="symbol", values="pe_ttm").reindex(index=close_w.index, columns=close_w.columns)
    pb_w = sv.pivot(index="date", columns="symbol", values="pb_ratio").reindex(index=close_w.index, columns=close_w.columns)
    dv_w = sv.pivot(index="date", columns="symbol", values="dv_ttm").reindex(index=close_w.index, columns=close_w.columns)
    mv_w = sv.pivot(index="date", columns="symbol", values="total_mv").reindex(index=close_w.index, columns=close_w.columns)
    med_mv = float(np.nanmedian(mv_w.to_numpy(dtype=np.float64)))
    mv_scale = 1e4 if med_mv < 1e9 else 1.0  # Tushare total_mv in 10k RMB
    mv_rmb_w = mv_w * mv_scale

    # Build 8 orthogonal causal factors
    ep_ttm = (1.0 / pe_w.where(pe_w > 0)).fillna(0.0)
    bp_val = (1.0 / pb_w.where(pb_w > 0)).fillna(0.0)
    div_yield = dv_w.fillna(0.0)
    low_vol_20d = -ret_w.rolling(20, min_periods=15).std()
    low_to_20d = -to_w.rolling(20, min_periods=15).mean()
    ret_60d = close_w / close_w.shift(60) - 1.0
    vol_60d = ret_w.rolling(60, min_periods=40).std().replace(0.0, np.nan)
    smooth_mom_60d = ret_60d / vol_60d
    rev_20d = -(close_w / close_w.shift(20) - 1.0)
    pv_corr_20d = -ret_w.rolling(20, min_periods=15).corr(to_w)
    short_pv_1d = -ret_w

    factors = {
        "ep_ttm": ep_ttm,
        "bp_val": bp_val,
        "div_yield": div_yield,
        "low_vol_20d": low_vol_20d,
        "low_to_20d": low_to_20d,
        "smooth_mom_60d": smooth_mom_60d,
        "rev_20d": rev_20d,
        "pv_corr_20d": pv_corr_20d,
    }

    return {
        "dates": close_w.index,
        "ret_w": ret_w,
        "adv20_rmb": adv20_rmb,
        "to_w": to_w,
        "pb_w": pb_w,
        "mv_rmb_w": mv_rmb_w,
        "short_pv_1d": short_pv_1d,
        "factors": factors,
        "industry_map": industry_map,
        "pit_members": pit_members,
        "pit_dates": pit_dates,
    }


def _get_pit_members(dt: pd.Timestamp, pit_dates: list[pd.Timestamp], pit_members: dict[pd.Timestamp, set[str]]) -> set[str]:
    eligible = [d for d in pit_dates if d <= dt]
    if not eligible:
        return pit_members[pit_dates[0]]
    return pit_members[eligible[-1]]


def run_ablation(dataset: dict[str, object], one_way_cost_bps: float = 15.5, align_attribution: bool = True) -> pd.DataFrame:
    """Run B0 / E1 / E2 / E3 ablation with strict PIT clustering and monthly 20d rebalancing."""
    dates: pd.DatetimeIndex = dataset["dates"]  # type: ignore[assignment]
    ret_w: pd.DataFrame = dataset["ret_w"]  # type: ignore[assignment]
    adv20_rmb: pd.DataFrame = dataset["adv20_rmb"]  # type: ignore[assignment]
    to_w: pd.DataFrame = dataset["to_w"]  # type: ignore[assignment]
    pb_w: pd.DataFrame = dataset["pb_w"]  # type: ignore[assignment]
    mv_rmb_w: pd.DataFrame = dataset["mv_rmb_w"]  # type: ignore[assignment]
    short_pv_1d: pd.DataFrame = dataset["short_pv_1d"]  # type: ignore[assignment]
    factors: dict[str, pd.DataFrame] = dataset["factors"]  # type: ignore[assignment]
    industry_map: Mapping[str, str] = dataset["industry_map"]  # type: ignore[assignment]
    pit_members: dict[pd.Timestamp, set[str]] = dataset["pit_members"]  # type: ignore[assignment]
    pit_dates: list[pd.Timestamp] = dataset["pit_dates"]  # type: ignore[assignment]

    rebal_indices = list(range(120, len(dates) - 21, 20))
    clusterer = DeterministicStockClusterer(StockClusterConfig(lookback_days=120, n_clusters=8, linkage_method="ward"))
    crowding_cfg = CrowdingConfig(history_window=252, min_history=6, discount_start_pct=0.80, max_discount=0.35)

    # Precompute PIT clusters, raw crowding, and realized 20d factor top-bottom returns per rebalance date
    snapshots = {}
    raw_crowding_rows = {}
    long_ex_rows = []
    veto_ex_rows = []
    meta_long_rows = {META_LOW_VOL: [], META_HIGH_VOL: []}
    meta_veto_rows = {META_LOW_VOL: [], META_HIGH_VOL: []}

    for idx in rebal_indices:
        dt = dates[idx]
        members = _get_pit_members(dt, pit_dates, pit_members)
        adv_row = adv20_rmb.loc[dt]
        elig = sorted(s for s in members if s in adv_row.index and np.isfinite(adv_row[s]) and adv_row[s] >= 3e7)

        snap = clusterer.fit_asof(ret_w, asof_date=dt, eligible_symbols=elig)
        snapshots[idx] = (elig, snap)

        ff = pd.DataFrame({f: factors[f].loc[dt, elig] for f in FACTOR_IDS}, index=elig)
        raw_c = compute_cross_sectional_crowding_raw(
            ff,
            turnover_series=to_w.loc[dt, elig],
            valuation_series=pb_w.loc[dt, elig],
            cluster_map=snap.cluster_map,
            cfg=crowding_cfg,
        )
        raw_crowding_rows[dt] = raw_c

        # Realized 20d forward return (strictly gated by cutoff <= t - 21 inside governor!)
        fwd20 = (1.0 + ret_w.iloc[idx + 1 : idx + 21][elig].fillna(0.0)).prod(axis=0) - 1.0
        univ_mean = float(fwd20.mean())

        if align_attribution:
            l_row, v_row = compute_aligned_factor_excess(
                ff,
                fwd20,
                industry_map=industry_map,
                cluster_map=snap.cluster_map,
                cluster_blend=0.25,
                total_mv_rmb=mv_rmb_w.loc[dt, elig],
                weighting_mode="sqrt_cap",
                top_frac=0.20,
            )
        else:
            l_row, v_row = {}, {}
        ml_row = {META_LOW_VOL: {}, META_HIGH_VOL: {}}
        mv_row = {META_LOW_VOL: {}, META_HIGH_VOL: {}}
        for f in FACTOR_IDS:
            s = ff[f].dropna()
            if not align_attribution:
                if len(s) < 10:
                    l_row[f] = 0.0
                    v_row[f] = 0.0
                else:
                    k = max(2, int(len(s) * 0.20))
                    order = s.sort_values(ascending=False, kind="mergesort")
                    top_r = float(fwd20.reindex(order.index[:k]).mean())
                    bot_r = float(fwd20.reindex(order.index[-k:]).mean())
                    l_row[f] = top_r - univ_mean
                    v_row[f] = univ_mean - bot_r

            for m_key in (META_LOW_VOL, META_HIGH_VOL):
                m_syms = [sym for sym in s.index if snap.meta_cluster_map.get(sym) == m_key]
                if len(m_syms) < 8:
                    ml_row[m_key][f] = l_row[f]
                    mv_row[m_key][f] = v_row[f]
                else:
                    ms = s.loc[m_syms]
                    mk = max(2, int(len(ms) * 0.25))
                    mo = ms.sort_values(ascending=False, kind="mergesort")
                    m_mean = float(fwd20.reindex(m_syms).mean())
                    ml_row[m_key][f] = float(fwd20.reindex(mo.index[:mk]).mean()) - m_mean
                    mv_row[m_key][f] = m_mean - float(fwd20.reindex(mo.index[-mk:]).mean())

        long_ex_rows.append(l_row)
        veto_ex_rows.append(v_row)
        for m_key in (META_LOW_VOL, META_HIGH_VOL):
            meta_long_rows[m_key].append(ml_row[m_key])
            meta_veto_rows[m_key].append(mv_row[m_key])

    long_ex_df = pd.DataFrame(long_ex_rows, columns=FACTOR_IDS)
    veto_ex_df = pd.DataFrame(veto_ex_rows, columns=FACTOR_IDS)
    meta_long_dfs = {k: pd.DataFrame(v, columns=FACTOR_IDS) for k, v in meta_long_rows.items()}
    meta_veto_dfs = {k: pd.DataFrame(v, columns=FACTOR_IDS) for k, v in meta_veto_rows.items()}
    raw_crowding_df = pd.DataFrame.from_dict(raw_crowding_rows, orient="index").sort_index()

    results = []
    daily_curves: dict[str, pd.Series] = {}

    for arm in ARMS:
        gov_cfg = V9GovernorConfig(
            cluster_blend=arm.cluster_blend,
            use_crowding_discount=arm.use_crowding_discount,
            use_meta_cluster_weights=arm.use_meta_cluster_weights,
            factor_cap=0.25,
            family_cap=0.45,
        )
        exec_cfg = V9ExecutionConfig(
            n_hold=40,
            hold_buffer=80,
            industry_cap=0.20,
            cluster_cap=arm.cluster_cap,
            unclustered_cap=0.10 if arm.cluster_cap < 1.0 else 1.0,
            max_monthly_turnover=0.25,
            weighting_mode="sqrt_cap",
            max_single_weight=0.07,
            enforce_weight_caps=(arm.cluster_cap < 1.0),
        )
        gov = ClusterAwareGovernorV9(FACTOR_IDS, config=gov_cfg, family_overrides=FAMILY_MAP)

        prev_w: dict[str, float] = {}
        daily_rets: list[tuple[pd.Timestamp, float]] = []
        turnovers: list[float] = []
        max_clu_weights: list[float] = []

        for pos, idx in enumerate(rebal_indices):
            dt = dates[idx]
            elig, snap = snapshots[idx]
            ff = pd.DataFrame({f: factors[f].loc[dt, elig] for f in FACTOR_IDS}, index=elig)
            c_pct = compute_causal_crowding_percentile(raw_crowding_df, asof_date=dt, cfg=crowding_cfg)

            wl, wv, meta_w = gov.compute_causal_weights(
                t=idx,
                signal_days=rebal_indices,
                long_ex_df=long_ex_df,
                veto_ex_df=veto_ex_df,
                crowding_pct=c_pct,
                meta_long_ex_dfs=meta_long_dfs,
                meta_veto_ex_dfs=meta_veto_dfs,
            )
            scores = gov.score_cross_section_v9(
                factor_frame=ff,
                industry_map=industry_map,
                cluster_map=snap.cluster_map,
                w_long=wl,
                w_veto=wv,
                meta_cluster_map=snap.meta_cluster_map,
                meta_weights=meta_w,
            )

            tradable = pd.Series(True, index=elig)
            new_w = build_buffered_weights_v9(
                prev_weights=prev_w,
                base_scores=scores,
                industry_map=industry_map,
                cluster_map=snap.cluster_map,
                tradable_mask=tradable,
                short_pv_scores=short_pv_1d.loc[dt, elig],
                total_mv_rmb=mv_rmb_w.loc[dt, elig],
                cfg=exec_cfg,
            )

            all_syms = set(prev_w.keys()) | set(new_w.keys())
            one_way_to = 0.5 * sum(abs(new_w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in all_syms)
            turnovers.append(one_way_to)
            cost = 2.0 * one_way_to * (one_way_cost_bps / 10000.0)

            clu_totals: dict[str, float] = {}
            for s, w in new_w.items():
                cid = snap.cluster_map.get(s, "C_UNCLUSTERED")
                clu_totals[cid] = clu_totals.get(cid, 0.0) + w
            max_clu_weights.append(max(clu_totals.values()) if clu_totals else 0.0)

            end_idx = rebal_indices[pos + 1] if (pos + 1) < len(rebal_indices) else min(idx + 20, len(dates) - 1)
            w_live = dict(new_w)
            for d_i in range(idx + 1, end_idx + 1):
                day_dt = dates[d_i]
                day_r = 0.0
                next_live: dict[str, float] = {}
                for s, w in w_live.items():
                    r = float(ret_w.loc[day_dt, s]) if (s in ret_w.columns and np.isfinite(ret_w.loc[day_dt, s])) else 0.0
                    day_r += w * r
                    next_live[s] = w * (1.0 + r)
                if d_i == idx + 1:
                    day_r -= cost
                tot = sum(next_live.values())
                w_live = {s: v / tot for s, v in next_live.items()} if tot > 1e-12 else {}
                daily_rets.append((day_dt, day_r))

            prev_w = w_live

        ret_s = pd.Series(dict(daily_rets)).sort_index()
        daily_curves[arm.name] = ret_s
        nav = (1.0 + ret_s).cumprod()
        n_days = len(ret_s)
        tot_ret = float(nav.iloc[-1] - 1.0)
        cagr = float((nav.iloc[-1] ** (252.0 / max(n_days, 1))) - 1.0)
        sharpe = float((ret_s.mean() / (ret_s.std(ddof=1) + 1e-12)) * np.sqrt(252.0))
        mdd = float((nav / nav.cummax() - 1.0).min())
        calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
        ann_to = float(np.sum(turnovers) * (252.0 / max(n_days, 1)))
        avg_max_clu = float(np.mean(max_clu_weights))

        results.append(
            {
                "arm": arm.name,
                "days": n_days,
                "tot_ret_pct": round(tot_ret * 100.0, 2),
                "cagr_pct": round(cagr * 100.0, 2),
                "sharpe": round(sharpe, 3),
                "mdd_pct": round(mdd * 100.0, 2),
                "calmar": round(calmar, 3),
                "ann_to_x": round(ann_to, 2),
                "avg_max_clu_w": round(avg_max_clu, 3),
            }
        )

    res_df = pd.DataFrame(results)
    b0_curve = daily_curves[ARMS[0].name]
    res_df["corr_vs_B0"] = [round(float(daily_curves[r["arm"]].corr(b0_curve)), 3) for _, r in res_df.iterrows()]
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha-Governor v9 B0/E1/E2/E3 Ablation Runner")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with FullA Parquet files")
    parser.add_argument("--cost-bps", type=float, default=15.5, help="One-way transaction cost in bps")
    parser.add_argument("--raw-attribution", action="store_true", help="Use raw equal-weight attribution instead of execution-aligned attribution")
    args = parser.parse_args()

    dataset = load_zz800_parquet_dataset(args.data_dir)
    res = run_ablation(dataset, one_way_cost_bps=args.cost_bps, align_attribution=not args.raw_attribution)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
