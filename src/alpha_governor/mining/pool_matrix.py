"""Variable stock-pool matrix builder (static PIT indices + dynamic v9.1 Ward clusters)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_governor.clustering.stock_cluster import (
    META_HIGH_VOL,
    META_LOW_VOL,
    DeterministicStockClusterer,
    StockClusterConfig,
)

from .candidate_bank import MarketDataBundle


@dataclass(frozen=True)
class PoolDefinition:
    """Definition and causal boolean membership mask (date x symbol) for one stock pool."""

    pool_id: str
    pool_type: str  # "BROAD" | "INDEX" | "DYNAMIC_CLUSTER" | "SECTOR"
    description: str
    mask: pd.DataFrame


@dataclass(frozen=True)
class PoolMatrixConfig:
    """Configuration for building the variable-pool matrix."""

    min_adv20_rmb: float = 30_000_000.0
    include_broad_fulla: bool = True
    include_index_pools: bool = True
    include_dynamic_clusters: bool = True
    include_top_sectors: int = 0
    min_sector_stocks: int = 40
    cluster_rebalance_step: int = 20
    cluster_config: StockClusterConfig = StockClusterConfig(
        lookback_days=120,
        min_coverage_ratio=0.75,
        n_clusters=8,
        shrinkage_lambda=0.20,
        linkage_method="ward",
        remove_market_beta=True,
    )


def _build_pit_index_mask(
    dates: pd.DatetimeIndex,
    symbols: Sequence[str],
    pit_members: Mapping[pd.Timestamp, set[str]],
) -> pd.DataFrame:
    """Build strictly causal PIT index membership mask (asof <= date)."""
    sym_list = [str(s) for s in symbols]
    sym_to_idx = {s: i for i, s in enumerate(sym_list)}
    pit_dates = sorted(pd.Timestamp(d) for d in pit_members.keys())
    mat = np.zeros((len(dates), len(sym_list)), dtype=bool)
    if not pit_dates:
        return pd.DataFrame(mat, index=dates, columns=sym_list)

    p_ptr = 0
    current_idx: list[int] = []
    # Before first PIT date, do not peek into the future -> leave False
    for i, dt in enumerate(dates):
        ts = pd.Timestamp(dt)
        while p_ptr < len(pit_dates) and pit_dates[p_ptr] <= ts:
            members = pit_members[pit_dates[p_ptr]]
            current_idx = [sym_to_idx[s] for s in members if s in sym_to_idx]
            p_ptr += 1
        if current_idx:
            mat[i, current_idx] = True
    return pd.DataFrame(mat, index=dates, columns=sym_list)


class PoolMatrixBuilder:
    """Builds a strictly causal dictionary of variable stock pools."""

    def __init__(self, config: PoolMatrixConfig | None = None) -> None:
        self.cfg = config or PoolMatrixConfig()

    def build(
        self,
        bundle: MarketDataBundle,
        selected_pools: Sequence[str] | None = None,
    ) -> tuple[dict[str, PoolDefinition], pd.DataFrame | None]:
        """Construct all requested causal pool masks plus rolling Ward cluster labels.

        Returns
        -------
        pools : dict[str, PoolDefinition]
            Mapping of ``pool_id -> PoolDefinition`` with aligned boolean masks.
        cluster_labels : pd.DataFrame | None
            Wide DataFrame of causal fine-grained Ward cluster labels (``C00..C07``)
            when dynamic clustering is enabled, else ``None``.
        """
        dates = bundle.close.index
        symbols = list(bundle.close.columns.astype(str))
        allowed = set(selected_pools) if selected_pools else None

        liquid_mask = (bundle.adv20_rmb >= self.cfg.min_adv20_rmb) & bundle.close.notna()
        liquid_mask = liquid_mask.reindex(index=dates, columns=symbols).fillna(False).astype(bool)

        pools: dict[str, PoolDefinition] = {}

        if self.cfg.include_broad_fulla and (allowed is None or "FullA_Liquid" in allowed):
            pools["FullA_Liquid"] = PoolDefinition(
                pool_id="FullA_Liquid",
                pool_type="BROAD",
                description=f"All tradable stocks with ADV20 >= {self.cfg.min_adv20_rmb / 1e6:.0f}M RMB",
                mask=liquid_mask,
            )

        # Static PIT index pools (HS300, ZZ500, ZZ1000, ZZ800, etc.)
        if self.cfg.include_index_pools and bundle.index_members:
            for idx_name, pit_map in sorted(bundle.index_members.items()):
                if not pit_map:
                    continue
                if allowed is not None and idx_name not in allowed:
                    continue
                raw_mask = _build_pit_index_mask(dates, symbols, pit_map)
                pool_type = "BROAD" if idx_name == "ZZ800" else "INDEX"
                pools[idx_name] = PoolDefinition(
                    pool_id=idx_name,
                    pool_type=pool_type,
                    description=f"PIT {idx_name} constituents with ADV20 >= {self.cfg.min_adv20_rmb / 1e6:.0f}M RMB",
                    mask=(raw_mask & liquid_mask),
                )

        # Optional industry sector pools
        if self.cfg.include_top_sectors > 0 and bundle.industry_map:
            counts: dict[str, list[str]] = {}
            for s in symbols:
                ind = bundle.industry_map.get(s, "UNKNOWN")
                if ind and ind != "UNKNOWN":
                    counts.setdefault(ind, []).append(s)
            top_inds = sorted(
                ((ind, syms) for ind, syms in counts.items() if len(syms) >= self.cfg.min_sector_stocks),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )[: self.cfg.include_top_sectors]
            for ind, syms in top_inds:
                pid = f"Sector_{ind}"
                if allowed is not None and pid not in allowed:
                    continue
                col_mask = pd.Series(False, index=symbols)
                col_mask.loc[syms] = True
                sec_mask = liquid_mask.mul(col_mask, axis=1).astype(bool)
                pools[pid] = PoolDefinition(
                    pool_id=pid,
                    pool_type="SECTOR",
                    description=f"Industry sector {ind} ({len(syms)} symbols) with liquidity floor",
                    mask=sec_mask,
                )

        # Dynamic v9.1 rolling deterministic Ward stock clusters
        cluster_labels: pd.DataFrame | None = None
        want_dyn = self.cfg.include_dynamic_clusters and (
            allowed is None
            or "Dyn_LOW_VOL_CLUSTER" in allowed
            or "Dyn_HIGH_VOL_CLUSTER" in allowed
        )
        if want_dyn and len(dates) >= max(30, self.cfg.cluster_config.lookback_days // 2):
            clusterer = DeterministicStockClusterer(self.cfg.cluster_config)
            fine_mat = pd.DataFrame(index=dates, columns=symbols, dtype=object)
            lo_mask = np.zeros((len(dates), len(symbols)), dtype=bool)
            hi_mask = np.zeros((len(dates), len(symbols)), dtype=bool)
            sym_to_idx = {s: i for i, s in enumerate(symbols)}

            step = max(1, int(self.cfg.cluster_rebalance_step))
            start_i = min(len(dates) - 1, max(20, self.cfg.cluster_config.lookback_days))
            last_snap = None
            for i in range(start_i, len(dates)):
                if last_snap is None or ((i - start_i) % step == 0):
                    dt = dates[i]
                    elig = [s for s, ok in zip(symbols, liquid_mask.iloc[i].to_numpy()) if ok]
                    if len(elig) >= 10:
                        last_snap = clusterer.fit_asof(
                            returns_wide=bundle.ret,
                            asof_date=dt,
                            eligible_symbols=elig,
                        )
                if last_snap is not None:
                    row_vals = [last_snap.cluster_map.get(s) for s in symbols]
                    fine_mat.iloc[i] = row_vals
                    for s, meta in last_snap.meta_cluster_map.items():
                        j = sym_to_idx.get(s)
                        if j is None:
                            continue
                        if meta == META_LOW_VOL:
                            lo_mask[i, j] = True
                        elif meta == META_HIGH_VOL:
                            hi_mask[i, j] = True

            cluster_labels = fine_mat
            if allowed is None or "Dyn_LOW_VOL_CLUSTER" in allowed:
                pools["Dyn_LOW_VOL_CLUSTER"] = PoolDefinition(
                    pool_id="Dyn_LOW_VOL_CLUSTER",
                    pool_type="DYNAMIC_CLUSTER",
                    description="Causal v9.1 rolling Ward low-volatility meta-cluster",
                    mask=pd.DataFrame(lo_mask, index=dates, columns=symbols) & liquid_mask,
                )
            if allowed is None or "Dyn_HIGH_VOL_CLUSTER" in allowed:
                pools["Dyn_HIGH_VOL_CLUSTER"] = PoolDefinition(
                    pool_id="Dyn_HIGH_VOL_CLUSTER",
                    pool_type="DYNAMIC_CLUSTER",
                    description="Causal v9.1 rolling Ward high-volatility meta-cluster",
                    mask=pd.DataFrame(hi_mask, index=dates, columns=symbols) & liquid_mask,
                )

        return pools, cluster_labels
