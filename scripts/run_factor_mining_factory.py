#!/usr/bin/env python3
"""Run Alpha-Governor v9.2 Fixed-Methodology Batch Factor x Pool Mining Factory.

Supports BOTH:
  1. Real Full-A Market Data Lake (Shared_Quant_Market_Data_FullA v2.3+/v2.4+ nested
     layout `daily/stock_daily/*.parquet` OR flat `sd_*.parquet` layout)
  2. Deterministic zero-RNG synthetic multi-pool benchmark (`--demo`)

Usage:
    # Full 9Y multi-source, multi-pool mining on local Full-A data lake:
    python3 scripts/run_factor_mining_factory.py \\
        --data-dir /path/to/Shared_Quant_Market_Data_FullA/market_data \\
        --start-date 2018-01-01 --end-date 2026-12-18 \\
        --out-dir reports/mining_v92_fulla

    # Quick zero-RNG verification demo:
    python3 scripts/run_factor_mining_factory.py --demo --out-dir /tmp/ag_mining_demo
"""

from __future__ import annotations

import argparse
import glob
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_governor.evaluation.v10_admission import V10AdmissionConfig, evaluate_v10_admission
from alpha_governor.mining import (
    FactorMiningFactory,
    MarketDataBundle,
    MiningConfig,
    PoolMatrixBuilder,
    PoolMatrixConfig,
    compute_candidate_factors,
    compute_v91_core_factors,
)
from alpha_governor.reporting.manifest_bridge import export_v10_factor_manifest


def _find_parquets(data_dir: str, nested_subdir: str, flat_pattern: str) -> list[str]:
    nested = sorted(glob.glob(os.path.join(data_dir, nested_subdir, "*.parquet")))
    if nested:
        return nested
    return sorted(glob.glob(os.path.join(data_dir, flat_pattern)))


def _find_meta_file(data_dir: str, filename: str) -> str | None:
    for rel in (os.path.join("meta", filename), filename):
        path = os.path.join(data_dir, rel)
        if os.path.isfile(path):
            return path
    return None


def _read_parquet_filtered(
    paths: Sequence[str],
    want_cols: Sequence[str],
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
    date_col: str = "date",
) -> pd.DataFrame:
    import pyarrow.parquet as pq

    parts: list[pd.DataFrame] = []
    for path in paths:
        avail = set(pq.read_schema(path).names)
        cols = [c for c in want_cols if c in avail]
        if date_col not in cols or "symbol" not in cols:
            continue
        df = pd.read_parquet(path, columns=cols)
        if df.empty:
            continue
        df[date_col] = pd.to_datetime(df[date_col])
        if start_ts is not None:
            df = df[df[date_col] >= start_ts]
        if end_ts is not None:
            df = df[df[date_col] <= end_ts]
        if not df.empty:
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _pit_align_announcements_to_daily(
    ann_df: pd.DataFrame,
    value_col: str,
    dates: pd.DatetimeIndex,
    symbols: Sequence[str],
    ann_col: str = "ann_date",
    max_stale_days: int = 180,
) -> pd.DataFrame | None:
    """Strictly causal PIT alignment: value observable on date t iff ann_date <= t."""
    if ann_df.empty or value_col not in ann_df.columns or ann_col not in ann_df.columns:
        return None
    sub = ann_df[["symbol", ann_col, value_col]].dropna(subset=["symbol", ann_col, value_col]).copy()
    if sub.empty:
        return None
    sub[ann_col] = pd.to_datetime(sub[ann_col])
    sub = sub.sort_values(["symbol", ann_col]).drop_duplicates(subset=["symbol", ann_col], keep="last")
    piv = sub.pivot(index=ann_col, columns="symbol", values=value_col)
    union_idx = piv.index.union(dates).sort_values()
    aligned = piv.reindex(index=union_idx, columns=symbols).ffill(limit=max_stale_days)
    return aligned.reindex(index=dates).astype(np.float64)


def load_fulla_market_bundle(
    data_dir: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> MarketDataBundle:
    """Load real Full-A or ZZ800 parquet lake into a strictly causal MarketDataBundle."""
    start_ts = pd.Timestamp(start_date) if start_date else None
    end_ts = pd.Timestamp(end_date) if end_date else None
    # Load extra 150 calendar days prior to start_date for rolling warmup
    load_start_ts = (start_ts - pd.Timedelta(days=150)) if start_ts is not None else None

    sd_paths = _find_parquets(data_dir, os.path.join("daily", "stock_daily"), "sd_*.parquet")
    if not sd_paths:
        raise FileNotFoundError(f"No stock_daily or sd_*.parquet files found under {data_dir}")

    sd = _read_parquet_filtered(
        sd_paths,
        ["symbol", "date", "open", "high", "low", "close", "volume", "amount"],
        load_start_ts,
        end_ts,
    )
    sd = sd.drop_duplicates(subset=["date", "symbol"]).sort_values(["date", "symbol"])

    # QFQ adj_factor
    adj_paths = _find_parquets(data_dir, os.path.join("daily", "adj_factor"), "adj_*.parquet")
    if adj_paths:
        adj = _read_parquet_filtered(adj_paths, ["symbol", "date", "adj_factor"], load_start_ts, end_ts)
        if not adj.empty:
            adj = adj.drop_duplicates(subset=["date", "symbol"])
            sd = sd.merge(adj, on=["date", "symbol"], how="left")
            sd["adj_factor"] = sd.groupby("symbol")["adj_factor"].ffill().fillna(1.0)
        else:
            sd["adj_factor"] = 1.0
    else:
        sd["adj_factor"] = 1.0

    for col in ("open", "high", "low", "close"):
        if col in sd.columns:
            sd[f"qfq_{col}"] = sd[col].astype(np.float64) * sd["adj_factor"].astype(np.float64)

    close_w = sd.pivot(index="date", columns="symbol", values="qfq_close").sort_index()
    dates = close_w.index
    symbols = list(close_w.columns.astype(str))
    close_w.columns = symbols

    open_w = sd.pivot(index="date", columns="symbol", values="qfq_open").reindex(index=dates, columns=symbols) if "qfq_open" in sd.columns else None
    high_w = sd.pivot(index="date", columns="symbol", values="qfq_high").reindex(index=dates, columns=symbols) if "qfq_high" in sd.columns else None
    low_w = sd.pivot(index="date", columns="symbol", values="qfq_low").reindex(index=dates, columns=symbols) if "qfq_low" in sd.columns else None
    vol_w = sd.pivot(index="date", columns="symbol", values="volume").reindex(index=dates, columns=symbols) if "volume" in sd.columns else None
    amt_w = sd.pivot(index="date", columns="symbol", values="amount").reindex(index=dates, columns=symbols) if "amount" in sd.columns else None

    ret_w = close_w.pct_change(fill_method=None)
    if amt_w is not None:
        med_amt = float(np.nanmedian(amt_w.to_numpy(dtype=np.float64)))
        amt_scale = 1000.0 if (np.isfinite(med_amt) and med_amt < 1e7) else 1.0
        amt_rmb = amt_w * amt_scale
        adv20_rmb = amt_rmb.rolling(20, min_periods=10).mean()
    else:
        amt_rmb = None
        adv20_rmb = pd.DataFrame(1e8, index=dates, columns=symbols)

    # Valuation (daily)
    sv_paths = _find_parquets(data_dir, os.path.join("daily", "stock_valuation"), "sv_*.parquet")
    to_w = pe_w = pb_w = dv_w = mv_rmb_w = None
    if sv_paths:
        sv = _read_parquet_filtered(
            sv_paths,
            ["symbol", "date", "turnover_rate", "turnover_ratio", "pe_ttm", "pb_ratio", "pb", "dv_ttm", "total_mv", "market_cap"],
            load_start_ts,
            end_ts,
        )
        if not sv.empty:
            sv = sv.drop_duplicates(subset=["date", "symbol"])
            if "turnover_rate" not in sv.columns and "turnover_ratio" in sv.columns:
                sv["turnover_rate"] = sv["turnover_ratio"]
            if "pb_ratio" not in sv.columns and "pb" in sv.columns:
                sv["pb_ratio"] = sv["pb"]
            if "total_mv" not in sv.columns and "market_cap" in sv.columns:
                sv["total_mv"] = sv["market_cap"]
            if "turnover_rate" in sv.columns:
                to_w = sv.pivot(index="date", columns="symbol", values="turnover_rate").reindex(index=dates, columns=symbols)
            if "pe_ttm" in sv.columns:
                pe_w = sv.pivot(index="date", columns="symbol", values="pe_ttm").reindex(index=dates, columns=symbols)
            if "pb_ratio" in sv.columns:
                pb_w = sv.pivot(index="date", columns="symbol", values="pb_ratio").reindex(index=dates, columns=symbols)
            if "dv_ttm" in sv.columns:
                dv_w = sv.pivot(index="date", columns="symbol", values="dv_ttm").reindex(index=dates, columns=symbols)
            if "total_mv" in sv.columns:
                raw_mv = sv.pivot(index="date", columns="symbol", values="total_mv").reindex(index=dates, columns=symbols)
                med_mv = float(np.nanmedian(raw_mv.to_numpy(dtype=np.float64)))
                mv_scale = 1e4 if (np.isfinite(med_mv) and med_mv < 1e9) else 1.0
                mv_rmb_w = raw_mv * mv_scale

    # Money flow (optional)
    mf_fields: dict[str, pd.DataFrame | None] = {
        k: None
        for k in ("net_mf_amount", "buy_elg_amount", "sell_elg_amount", "buy_lg_amount", "sell_lg_amount", "buy_sm_amount", "sell_sm_amount")
    }
    mf_paths = _find_parquets(data_dir, os.path.join("daily", "money_flow"), "mf_*.parquet")
    if mf_paths:
        mf = _read_parquet_filtered(mf_paths, ["symbol", "date", *mf_fields.keys()], load_start_ts, end_ts)
        if not mf.empty:
            mf = mf.drop_duplicates(subset=["date", "symbol"])
            for k in mf_fields:
                if k in mf.columns:
                    raw_k = mf.pivot(index="date", columns="symbol", values=k).reindex(index=dates, columns=symbols)
                    # Tushare money_flow amounts are in 10k RMB
                    mf_fields[k] = raw_k * 1e4

    # Margin trading (optional)
    mg_fields: dict[str, pd.DataFrame | None] = {k: None for k in ("rzye", "rzmre", "rzche", "rqye")}
    mg_paths = _find_parquets(data_dir, os.path.join("daily", "margin_trading"), "margin_*.parquet")
    if mg_paths:
        mg = _read_parquet_filtered(mg_paths, ["symbol", "date", *mg_fields.keys()], load_start_ts, end_ts)
        if not mg.empty:
            mg = mg.drop_duplicates(subset=["date", "symbol"])
            for k in mg_fields:
                if k in mg.columns:
                    mg_fields[k] = mg.pivot(index="date", columns="symbol", values=k).reindex(index=dates, columns=symbols)

    # PIT Fundamentals (optional)
    roe_pit = ocf_pit = gm_pit = holder_chg_pit = None
    fi_paths = _find_parquets(data_dir, os.path.join("quarterly", "fina_indicator"), "fina_indicator*.parquet")
    if fi_paths:
        fi = _read_parquet_filtered(
            fi_paths,
            ["symbol", "ann_date", "roe", "ocf_to_opincome", "grossprofit_margin"],
            None,
            end_ts,
            date_col="ann_date",
        )
        if not fi.empty:
            roe_pit = _pit_align_announcements_to_daily(fi, "roe", dates, symbols)
            ocf_pit = _pit_align_announcements_to_daily(fi, "ocf_to_opincome", dates, symbols)
            gm_pit = _pit_align_announcements_to_daily(fi, "grossprofit_margin", dates, symbols)

    sh_paths = _find_parquets(data_dir, os.path.join("quarterly", "shareholder"), "shareholder*.parquet")
    if sh_paths:
        sh = _read_parquet_filtered(sh_paths, ["symbol", "ann_date", "holder_num"], None, end_ts, date_col="ann_date")
        if not sh.empty:
            sh = sh.sort_values(["symbol", "ann_date"]).drop_duplicates(subset=["symbol", "ann_date"], keep="last")
            sh["holder_num_chg"] = sh.groupby("symbol")["holder_num"].pct_change(fill_method=None)
            holder_chg_pit = _pit_align_announcements_to_daily(sh, "holder_num_chg", dates, symbols)

    # PIT Events (optional)
    forecast_pit = repurchase_pit = None
    pf_paths = _find_parquets(data_dir, os.path.join("event", "performance_forecast"), "performance_forecast*.parquet")
    if pf_paths:
        pf = _read_parquet_filtered(pf_paths, ["symbol", "ann_date", "p_change_min", "p_change_max"], None, end_ts, date_col="ann_date")
        if not pf.empty and "p_change_min" in pf.columns:
            pf["p_change_mid"] = 0.5 * (
                pf["p_change_min"].astype(np.float64) + pf.get("p_change_max", pf["p_change_min"]).astype(np.float64)
            )
            forecast_pit = _pit_align_announcements_to_daily(pf, "p_change_mid", dates, symbols, max_stale_days=60)

    rp_paths = _find_parquets(data_dir, os.path.join("event", "repurchase"), "repurchase*.parquet")
    if rp_paths and mv_rmb_w is not None:
        rp = _read_parquet_filtered(rp_paths, ["symbol", "ann_date", "amount"], None, end_ts, date_col="ann_date")
        if not rp.empty:
            rp_amt = _pit_align_announcements_to_daily(rp, "amount", dates, symbols, max_stale_days=120)
            if rp_amt is not None:
                repurchase_pit = rp_amt / mv_rmb_w.where(mv_rmb_w > 0.0)

    # Meta: stock_info + index_weight
    industry_map: dict[str, str] = {}
    sinfo_path = _find_meta_file(data_dir, "stock_info.parquet")
    if sinfo_path:
        sinfo = pd.read_parquet(sinfo_path)
        if "symbol" in sinfo.columns and "industry" in sinfo.columns:
            industry_map = dict(zip(sinfo["symbol"].astype(str), sinfo["industry"].fillna("UNKNOWN").astype(str)))

    index_members: dict[str, dict[pd.Timestamp, set[str]]] = {}
    iw_path = _find_meta_file(data_dir, "index_weight.parquet")
    if iw_path:
        iw = pd.read_parquet(iw_path)
        if {"index_code", "date", "symbol"}.issubset(iw.columns):
            iw["date"] = pd.to_datetime(iw["date"])
            code_map = {"000300.SH": "HS300", "000905.SH": "ZZ500", "000852.SH": "ZZ1000"}
            for code, name in code_map.items():
                sub = iw[iw["index_code"] == code]
                if not sub.empty:
                    index_members[name] = {pd.Timestamp(d): set(g["symbol"].astype(str)) for d, g in sub.groupby("date")}
            zz800 = iw[iw["index_code"].isin(["000300.SH", "000905.SH"])]
            if not zz800.empty:
                index_members["ZZ800"] = {pd.Timestamp(d): set(g["symbol"].astype(str)) for d, g in zz800.groupby("date")}

    return MarketDataBundle(
        close=close_w,
        ret=ret_w,
        adv20_rmb=adv20_rmb,
        open=open_w,
        high=high_w,
        low=low_w,
        volume=vol_w,
        amount=amt_rmb,
        turnover=to_w,
        pe_ttm=pe_w,
        pb_ratio=pb_w,
        dv_ttm=dv_w,
        total_mv=mv_rmb_w,
        net_mf_amount=mf_fields["net_mf_amount"],
        buy_elg_amount=mf_fields["buy_elg_amount"],
        sell_elg_amount=mf_fields["sell_elg_amount"],
        buy_lg_amount=mf_fields["buy_lg_amount"],
        sell_lg_amount=mf_fields["sell_lg_amount"],
        buy_sm_amount=mf_fields["buy_sm_amount"],
        sell_sm_amount=mf_fields["sell_sm_amount"],
        rzye=mg_fields["rzye"],
        rzmre=mg_fields["rzmre"],
        rzche=mg_fields["rzche"],
        rqye=mg_fields["rqye"],
        roe_pit=roe_pit,
        ocf_to_op_pit=ocf_pit,
        gross_margin_pit=gm_pit,
        holder_num_chg_pit=holder_chg_pit,
        forecast_surprise_pit=forecast_pit,
        repurchase_yield_pit=repurchase_pit,
        industry_map=industry_map,
        index_members=index_members,
    )


def build_synthetic_demo_bundle(n_days: int = 560, n_stocks: int = 90) -> MarketDataBundle:
    """Build a deterministic (zero-RNG) multi-pool synthetic bundle for verification."""
    dates = pd.bdate_range("2022-01-04", periods=n_days)
    symbols = [f"S{i:04d}.SH" for i in range(n_stocks)]
    t_idx = np.arange(n_days, dtype=np.float64)[:, None]
    s_idx = np.arange(n_stocks, dtype=np.float64)[None, :]

    # Deterministic latent signals (0 RNG, pure trigonometric/hash-free arithmetic)
    # 1) Persistent broad-universe fundamental/quality signal (orthogonal to price rev)
    roe_latent = np.sin(0.017 * t_idx + 0.37 * s_idx) + 0.6 * np.cos(0.009 * t_idx - 0.19 * s_idx)
    # 2) Institutional money-flow signal stronger in small/high-vol pool (s >= 45)
    elg_latent = np.cos(0.023 * t_idx + 0.53 * s_idx)
    # 3) Common market + 2-cluster thematic factors (low-vol s < 45 vs high-vol s >= 45)
    mkt = 0.004 * np.sin(0.05 * t_idx)
    cluster_wave = np.where(s_idx < n_stocks // 2, 0.005 * np.cos(0.07 * t_idx), 0.014 * np.sin(0.09 * t_idx))
    idio = 0.008 * np.sin(0.31 * t_idx + 1.17 * s_idx) * np.cos(0.13 * t_idx - 0.71 * s_idx)

    # Strictly causal lagged predictive links: signal at t drives return at t+1..t+20
    roe_lag = np.vstack([np.zeros((1, n_stocks)), roe_latent[:-1]])
    elg_lag = np.vstack([np.zeros((1, n_stocks)), elg_latent[:-1]])
    specialist_boost = np.where(s_idx >= n_stocks // 2, 0.0022 * elg_lag, 0.0001 * elg_lag)

    ret_mat = mkt + cluster_wave + idio + 0.0014 * roe_lag + specialist_boost
    close_mat = 20.0 * np.cumprod(1.0 + np.clip(ret_mat, -0.09, 0.09), axis=0)
    open_mat = close_mat / (1.0 + 0.4 * ret_mat)
    high_mat = np.maximum(open_mat, close_mat) * (1.0 + 0.012 + 0.006 * np.abs(np.sin(0.19 * t_idx + s_idx)))
    low_mat = np.minimum(open_mat, close_mat) * (1.0 - 0.012 - 0.006 * np.abs(np.cos(0.17 * t_idx + s_idx)))

    amt_mat = 8e7 * (1.0 + 0.4 * np.sin(0.04 * t_idx + 0.2 * s_idx))
    to_mat = 0.02 + 0.015 * (s_idx >= n_stocks // 2) + 0.005 * np.abs(np.sin(0.11 * t_idx + 0.3 * s_idx))
    mv_mat = np.where(s_idx < n_stocks // 2, 5e10, 1.2e10) * (1.0 + 0.1 * np.sin(0.01 * t_idx + s_idx))

    close_df = pd.DataFrame(close_mat, index=dates, columns=symbols)
    ret_df = close_df.pct_change(fill_method=None).fillna(0.0)
    amt_df = pd.DataFrame(amt_mat, index=dates, columns=symbols)
    adv20_df = amt_df.rolling(20, min_periods=1).mean()

    buy_elg = pd.DataFrame(amt_mat * (0.25 + 0.08 * elg_latent), index=dates, columns=symbols)
    sell_elg = pd.DataFrame(amt_mat * (0.25 - 0.08 * elg_latent), index=dates, columns=symbols)
    buy_lg = pd.DataFrame(amt_mat * (0.20 + 0.02 * elg_latent), index=dates, columns=symbols)
    sell_lg = pd.DataFrame(amt_mat * (0.20 - 0.02 * elg_latent), index=dates, columns=symbols)
    buy_sm = pd.DataFrame(amt_mat * (0.15 - 0.02 * elg_latent), index=dates, columns=symbols)
    sell_sm = pd.DataFrame(amt_mat * (0.15 + 0.02 * elg_latent), index=dates, columns=symbols)

    index_members = {
        "HS300": {dates[0]: set(symbols[:45])},
        "ZZ1000": {dates[0]: set(symbols[45:])},
        "ZZ800": {dates[0]: set(symbols[:70])},
    }
    industry_map = {s: f"IND_{i % 3}" for i, s in enumerate(symbols)}

    return MarketDataBundle(
        close=close_df,
        ret=ret_df,
        adv20_rmb=adv20_df,
        open=pd.DataFrame(open_mat, index=dates, columns=symbols),
        high=pd.DataFrame(high_mat, index=dates, columns=symbols),
        low=pd.DataFrame(low_mat, index=dates, columns=symbols),
        amount=amt_df,
        turnover=pd.DataFrame(to_mat, index=dates, columns=symbols),
        pe_ttm=pd.DataFrame(15.0 + 5.0 * np.cos(0.02 * t_idx + 0.4 * s_idx), index=dates, columns=symbols),
        pb_ratio=pd.DataFrame(2.0 + 0.6 * np.sin(0.03 * t_idx + 0.5 * s_idx), index=dates, columns=symbols),
        dv_ttm=pd.DataFrame(0.03 + 0.01 * np.cos(0.01 * t_idx + 0.2 * s_idx), index=dates, columns=symbols),
        total_mv=pd.DataFrame(mv_mat, index=dates, columns=symbols),
        net_mf_amount=buy_elg - sell_elg,
        buy_elg_amount=buy_elg,
        sell_elg_amount=sell_elg,
        buy_lg_amount=buy_lg,
        sell_lg_amount=sell_lg,
        buy_sm_amount=buy_sm,
        sell_sm_amount=sell_sm,
        roe_pit=pd.DataFrame(0.12 + 0.06 * roe_latent, index=dates, columns=symbols),
        ocf_to_op_pit=pd.DataFrame(0.9 + 0.2 * np.sin(0.02 * t_idx + 0.9 * s_idx), index=dates, columns=symbols),
        industry_map=industry_map,
        index_members=index_members,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Alpha-Governor v9.2 Fixed-Methodology Batch Factor Mining Factory")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to Full-A parquet lake (or flat parquet dir)")
    parser.add_argument("--demo", action="store_true", help="Run deterministic zero-RNG synthetic multi-pool demo")
    parser.add_argument("--start-date", type=str, default="2018-01-01", help="Evaluation start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Evaluation end date (YYYY-MM-DD)")
    parser.add_argument("--pools", type=str, default="all", help="Comma-separated pool IDs or 'all'")
    parser.add_argument("--families", type=str, default="all", help="Comma-separated candidate families or 'all'")
    parser.add_argument("--horizon", type=int, default=20, help="Non-overlapping rebalance horizon in trading days")
    parser.add_argument("--min-adv-m", type=float, default=30.0, help="Minimum 20d ADV liquidity floor in million RMB")
    parser.add_argument("--out-dir", type=str, default="reports/mining_v92", help="Output directory for CSV/JSON/MD reports")
    parser.add_argument("--export-manifest", type=str, default=None, help="Optional output path for factor_manifest/1.0 JSON")
    parser.add_argument("--manifest-pool", type=str, default=None, help="Optional pool_id filter when exporting factor_manifest/1.0")
    parser.add_argument("--run-v10-admission", action="store_true", help="Run full v10 16-point admission probes before manifest export")
    parser.add_argument("--generated-at", type=str, default=None, help="Optional deterministic ISO-8601 UTC timestamp for manifest")
    parser.add_argument("--factor-compute-commit", type=str, default="", help="Optional factor-compute commit SHA for manifest provenance")
    parser.add_argument("--factor-evaluation-commit", type=str, default="", help="Optional factor-evaluation commit SHA for manifest provenance")
    args = parser.parse_args(argv)

    if args.demo or not args.data_dir:
        bundle = build_synthetic_demo_bundle()
    else:
        bundle = load_fulla_market_bundle(args.data_dir, start_date=args.start_date, end_date=args.end_date)

    selected_pools = None if args.pools.strip().lower() == "all" else [p.strip() for p in args.pools.split(",") if p.strip()]
    selected_families = None if args.families.strip().lower() == "all" else [f.strip().upper() for f in args.families.split(",") if f.strip()]

    pool_builder = PoolMatrixBuilder(
        PoolMatrixConfig(
            min_adv20_rmb=args.min_adv_m * 1e6,
            cluster_rebalance_step=args.horizon,
        )
    )
    pools, cluster_labels = pool_builder.build(bundle, selected_pools=selected_pools)
    if cluster_labels is not None:
        bundle.cluster_labels = cluster_labels

    candidates, skipped = compute_candidate_factors(bundle, families=selected_families)
    core_factors = compute_v91_core_factors(bundle)

    # Trim evaluation window to [start_date, end_date] after rolling indicators are computed
    if not args.demo and args.start_date:
        s_ts = pd.Timestamp(args.start_date)
        valid_idx = bundle.close.index >= s_ts
        bundle.close = bundle.close.loc[valid_idx]
        bundle.ret = bundle.ret.loc[valid_idx]
        bundle.adv20_rmb = bundle.adv20_rmb.loc[valid_idx]
        pools = {
            pid: type(pdef)(pdef.pool_id, pdef.pool_type, pdef.description, pdef.mask.loc[valid_idx])
            for pid, pdef in pools.items()
        }
        candidates = {fid: df.loc[valid_idx] for fid, df in candidates.items()}
        core_factors = {fid: df.loc[valid_idx] for fid, df in core_factors.items()}

    factory = FactorMiningFactory(MiningConfig(horizon_days=args.horizon))
    report = factory.run(
        bundle=bundle,
        pools=pools,
        candidates=candidates,
        core_factors=core_factors,
        skipped_factors=skipped,
    )
    paths = report.save_artifacts(args.out_dir)

    manifest_payload = None
    if args.export_manifest:
        if args.run_v10_admission:
            dates = bundle.close.index
            warmup = min(60, max(0, len(dates) // 5))
            reb_dates = dates[warmup :: args.horizon]
            fwd_daily = bundle.close.pct_change(args.horizon, fill_method=None).shift(-args.horizon)
            fwd_delay1_daily = bundle.close.shift(-1).pct_change(args.horizon, fill_method=None).shift(-args.horizon)
            fwd_reb = fwd_daily.reindex(reb_dates)
            fwd_delay1_reb = fwd_delay1_daily.reindex(reb_dates)
            adv20_reb = bundle.adv20_rmb.reindex(reb_dates) if bundle.adv20_rmb is not None else None
            size_reb = np.log(bundle.total_mv.clip(lower=1.0)).reindex(reb_dates) if bundle.total_mv is not None else None
            core_reb = {cid: cdf.reindex(reb_dates) for cid, cdf in core_factors.items()}
            v10_cfg = V10AdmissionConfig(horizon_days=args.horizon)

            target_scores = [
                s for s in report.scores
                if (args.manifest_pool is None or s.pool_id == args.manifest_pool) and s.passed_individual
            ]
            if not target_scores:
                target_scores = [
                    s for s in report.scores
                    if args.manifest_pool is None or s.pool_id == args.manifest_pool
                ]
            verdicts = [
                evaluate_v10_admission(
                    factor_id=s.factor_id,
                    pool_id=s.pool_id,
                    factor_reb=candidates[s.factor_id].reindex(reb_dates),
                    fwd_ret_reb=fwd_reb,
                    pool_mask=pools[s.pool_id].mask.reindex(reb_dates).fillna(False),
                    factor_daily=candidates[s.factor_id],
                    fwd_ret_daily=fwd_daily,
                    adv20_reb=adv20_reb,
                    ind_map=bundle.industry_map,
                    core_panels_reb=core_reb,
                    size_panel_reb=size_reb,
                    fwd_ret_delay1_reb=fwd_delay1_reb,
                    config=v10_cfg,
                )
                for s in target_scores
                if s.factor_id in candidates and s.pool_id in pools
            ]
            manifest_payload = export_v10_factor_manifest(
                verdicts,
                output_path=args.export_manifest,
                pool_id=args.manifest_pool,
                factor_compute_commit=args.factor_compute_commit,
                factor_evaluation_commit=args.factor_evaluation_commit,
                generated_at=args.generated_at,
                default_horizon=args.horizon,
            )
        else:
            manifest_payload = export_v10_factor_manifest(
                report,
                output_path=args.export_manifest,
                pool_id=args.manifest_pool,
                factor_compute_commit=args.factor_compute_commit,
                factor_evaluation_commit=args.factor_evaluation_commit,
                generated_at=args.generated_at,
                default_horizon=args.horizon,
            )
        paths["factor_manifest"] = args.export_manifest

    print(report.to_markdown(top_n=20))
    print("Saved artifacts:")
    for k, v in paths.items():
        print(f"  - {k}: {v}")
    if manifest_payload is not None:
        print(
            f"Exported factor_manifest/1.0 ({len(manifest_payload['factors'])} admitted factors) -> {args.export_manifest}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
