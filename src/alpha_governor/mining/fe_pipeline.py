"""Factor-Evaluation native 6-Gate batch audit pipeline for Alpha-Governor mined factors.

Alpha-Governor is responsible for factor generation (``factors/``, ``mining/candidate_bank.py``,
``mining/pool_matrix.py``) and portfolio governance/execution. All factor statistical testing,
6-Gate admission, redundancy deduplication, and ``factor_manifest/1.0`` emission are delegated
exclusively to ``factor_evaluation.audit_factor_batch`` and
``factor_evaluation.export_admitted_factors_manifest``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from factor_evaluation import (
    BatchAdmissionResult,
    audit_factor_batch,
    export_admitted_factors_manifest,
)

from .candidate_bank import CANDIDATE_SPEC_MAP, MarketDataBundle
from .pool_matrix import PoolDefinition


@dataclass(frozen=True)
class FEBatchAuditConfig:
    """Parameters forwarded directly to ``factor_evaluation.audit_factor_batch``."""

    primary_horizon: int = 20
    horizons: tuple[int, ...] = (5, 10, 20)
    entry_shift: int = 1
    min_coverage: float = 0.70
    min_cross_section: int = 10
    min_icir: float = 0.45
    min_half_life_days: float = 5.0
    max_library_corr: float = 0.75
    require_long_only: bool = True
    n_groups: int = 5
    buy_cost_bps: float = 15.0
    sell_cost_bps: float = 20.0
    fdr_method: Literal["BH", "BY"] = "BH"
    fdr_alpha: float | None = None


@dataclass
class MultiPoolAuditReport:
    """Multi-pool wrapper over native ``factor_evaluation.BatchAdmissionResult`` objects."""

    config: FEBatchAuditConfig
    pool_results: dict[str, BatchAdmissionResult]
    skipped_factors: dict[str, str]
    n_dates: int
    n_symbols: int
    start_date: str
    end_date: str

    def summary_dataframe(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for pool_id in sorted(self.pool_results.keys()):
            df = self.pool_results[pool_id].summary.copy()
            if df.empty:
                continue
            df.insert(0, "pool_id", pool_id)
            frames.append(df)
        if not frames:
            return pd.DataFrame(
                columns=["pool_id", "factor_name", "route", "admitted", "non_overlapping_icir"]
            )
        return pd.concat(frames, ignore_index=True)

    def admitted_dataframe(self) -> pd.DataFrame:
        df = self.summary_dataframe()
        if df.empty or "admitted" not in df.columns:
            return df
        return df[df["admitted"].astype(bool)].reset_index(drop=True)

    def to_markdown(self, top_n: int = 20) -> str:
        summary = self.summary_dataframe()
        admitted = self.admitted_dataframe()
        lines = [
            "# Alpha-Governor -> Factor-Evaluation 6-Gate Audit Report",
            "",
            f"- Window: `{self.start_date}` .. `{self.end_date}` ({self.n_dates} dates x {self.n_symbols} symbols)",
            f"- Pools audited: `{', '.join(sorted(self.pool_results.keys()))}`",
            f"- Total factor x pool audits: `{len(summary)}` | Admitted: `{len(admitted)}` | Skipped: `{len(self.skipped_factors)}`",
            "",
        ]
        if summary.empty:
            lines.append("_No factor x pool records produced._")
            return "\n".join(lines)

        ranked = summary.sort_values(
            by=["admitted", "non_overlapping_icir", "pool_id", "factor_name"],
            ascending=[False, False, True, True],
            na_position="last",
        ).head(top_n)
        lines.extend(
            [
                "| pool_id | factor_name | route | admitted | dir | icir | half_life | max_corr | top_active |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ranked.itertuples(index=False):
            icir = f"{row.non_overlapping_icir:.3f}" if pd.notna(row.non_overlapping_icir) else "nan"
            hl = f"{row.half_life_days:.1f}" if pd.notna(row.half_life_days) else "nan"
            corr = f"{row.max_library_corr:.2f}" if pd.notna(row.max_library_corr) else "nan"
            top_ex = f"{row.top_active_excess:.2%}" if pd.notna(row.top_active_excess) else "nan"
            lines.append(
                f"| {row.pool_id} | {row.factor_name} | {row.route} | {bool(row.admitted)} "
                f"| {int(row.effective_direction) if pd.notna(row.effective_direction) else 0} | {icir} | {hl} | {corr} | {top_ex} |"
            )
        return "\n".join(lines)

    def export_manifest(
        self,
        pool_id: str,
        output_path: str | Path | None = None,
        *,
        factor_compute_commit: str = "",
        factor_evaluation_commit: str = "",
        generated_at: str | None = None,
    ) -> dict[str, Any]:
        """Export one pool's ``BatchAdmissionResult`` as ``factor_manifest/1.0`` via ``factor_evaluation``."""
        if pool_id not in self.pool_results:
            raise KeyError(
                f"Unknown pool_id {pool_id!r}; available pools: {sorted(self.pool_results.keys())}"
            )
        return export_admitted_factors_manifest(
            self.pool_results[pool_id],
            output_path=output_path,
            factor_compute_commit=factor_compute_commit,
            factor_evaluation_commit=factor_evaluation_commit,
            generated_at=generated_at,
            default_horizon=self.config.primary_horizon,
        )

    def save_artifacts(
        self,
        out_dir: str | Path,
        *,
        manifest_pool: str | None = None,
        factor_compute_commit: str = "",
        factor_evaluation_commit: str = "",
        generated_at: str | None = None,
    ) -> dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        summary_path = out / "fe_audit_summary.csv"
        admitted_path = out / "fe_admitted_factors.csv"
        report_path = out / "fe_audit_report.md"

        self.summary_dataframe().to_csv(summary_path, index=False)
        self.admitted_dataframe().to_csv(admitted_path, index=False)
        report_path.write_text(self.to_markdown(top_n=50), encoding="utf-8")

        paths: dict[str, str] = {
            "summary_csv": str(summary_path),
            "admitted_csv": str(admitted_path),
            "report_md": str(report_path),
        }

        if manifest_pool is not None:
            m_path = out / "admitted_factors_manifest.json"
            self.export_manifest(
                manifest_pool,
                output_path=m_path,
                factor_compute_commit=factor_compute_commit,
                factor_evaluation_commit=factor_evaluation_commit,
                generated_at=generated_at,
            )
            paths["factor_manifest"] = str(m_path)
        else:
            for pid in sorted(self.pool_results.keys()):
                m_path = out / f"admitted_factors_manifest_{pid}.json"
                self.export_manifest(
                    pid,
                    output_path=m_path,
                    factor_compute_commit=factor_compute_commit,
                    factor_evaluation_commit=factor_evaluation_commit,
                    generated_at=generated_at,
                )
                paths[f"factor_manifest_{pid}"] = str(m_path)
        return paths


def evaluate_candidates_with_factor_evaluation(
    bundle: MarketDataBundle,
    pools: Mapping[str, PoolDefinition],
    candidates: Mapping[str, pd.DataFrame],
    *,
    core_factors: Mapping[str, pd.DataFrame] | None = None,
    skipped_factors: Mapping[str, str] | None = None,
    config: FEBatchAuditConfig | None = None,
    use_direction_hints: bool = False,
) -> MultiPoolAuditReport:
    """Evaluate Alpha-Governor generated factors exclusively via ``factor_evaluation.audit_factor_batch``."""
    cfg = config or FEBatchAuditConfig()
    close = bundle.close
    cand_dict = {fid: df.reindex(index=close.index, columns=close.columns) for fid, df in sorted(candidates.items())}
    lib_dict = (
        {cid: df.reindex(index=close.index, columns=close.columns) for cid, df in sorted(core_factors.items())}
        if core_factors
        else None
    )

    directions: dict[str, Literal[1, -1]] | None = None
    if use_direction_hints:
        hints: dict[str, Literal[1, -1]] = {}
        for fid in cand_dict:
            spec = CANDIDATE_SPEC_MAP.get(fid)
            if spec is not None and spec.direction_hint in (-1, 1):
                hints[fid] = spec.direction_hint  # type: ignore[assignment]
        directions = hints or None

    pool_results: dict[str, BatchAdmissionResult] = {}
    for pid in sorted(pools.keys()):
        pdef = pools[pid]
        eligible = pdef.mask.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
        pool_results[pid] = audit_factor_batch(
            candidates=cand_dict,
            close=close,
            eligible=eligible,
            existing_library=lib_dict,
            directions=directions,
            primary_horizon=cfg.primary_horizon,
            horizons=tuple(sorted(set(cfg.horizons) | {cfg.primary_horizon})),
            entry_shift=cfg.entry_shift,
            min_coverage=cfg.min_coverage,
            min_cross_section=cfg.min_cross_section,
            min_icir=cfg.min_icir,
            min_half_life_days=cfg.min_half_life_days,
            max_library_corr=cfg.max_library_corr,
            require_long_only=cfg.require_long_only,
            n_groups=cfg.n_groups,
            buy_cost_bps=cfg.buy_cost_bps,
            sell_cost_bps=cfg.sell_cost_bps,
            fdr_method=cfg.fdr_method,
            fdr_alpha=cfg.fdr_alpha,
        )

    idx = close.index
    start_str = str(pd.Timestamp(idx[0]).date()) if len(idx) > 0 else ""
    end_str = str(pd.Timestamp(idx[-1]).date()) if len(idx) > 0 else ""
    return MultiPoolAuditReport(
        config=cfg,
        pool_results=pool_results,
        skipped_factors=dict(skipped_factors or {}),
        n_dates=len(idx),
        n_symbols=close.shape[1],
        start_date=start_str,
        end_date=end_str,
    )


__all__ = [
    "FEBatchAuditConfig",
    "MultiPoolAuditReport",
    "evaluate_candidates_with_factor_evaluation",
]
