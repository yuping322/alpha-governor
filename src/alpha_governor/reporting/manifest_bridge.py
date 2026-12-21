"""Four-layer quant architecture manifest bridge (Alpha-Governor -> Factor-Evaluation -> Strategy-Evaluation / SAA).

Converts Alpha-Governor v10 ``V10AdmissionVerdict`` records or v9.2 ``MiningReport``
summaries into ``factor_evaluation.BatchAdmissionResult`` objects and delegates
``factor_manifest/1.0`` emission strictly to ``factor_evaluation.export_admitted_factors_manifest``
as the single source of truth (SSOT).

Design invariants:
  - Zero private imports from ``factor_evaluation``.
  - Zero custom JSON assembly for ``factor_manifest/1.0``.
  - Routes restricted strictly to ``{"MAIN_POOL", "GATE_ONLY", "REJECT"}`` so every
    exported entry is accepted by ``strategy-evaluation`` Gate 1 whitelist validation.
  - Fail-closed Gate 6 tradability: coarse ``MiningReport`` exports always carry
    ``gate6_pass=False`` because they lack full v10 execution/capacity/delay probes.
  - Fail-closed direction consensus: admitted multi-pool records with conflicting
    ``direction`` (+1 vs -1) raise ``ValueError`` unless explicitly relaxed.
  - Zero-RNG bit-identical determinism when ``generated_at`` is supplied.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from factor_evaluation import (
    AdmissionGateCheck,
    BatchAdmissionResult,
    FactorAdmissionResult,
    export_admitted_factors_manifest,
)

from ..evaluation.v10_admission import V10AdmissionVerdict
from ..mining.factory import FactorPoolScore, MiningReport

TRACK_TO_ROUTE: dict[str, str] = {
    "LONG_ALPHA": "MAIN_POOL",
    "DUAL_TRACK": "MAIN_POOL",
    "RIGHT_TAIL_PIT_ALPHA": "MAIN_POOL",
    "AVOIDANCE_GATE": "GATE_ONLY",
    "BINARY_EVENT_GATE": "GATE_ONLY",
    "REJECTED": "REJECT",
}

_ROUTE_PRIORITY: dict[str, int] = {
    "MAIN_POOL": 2,
    "GATE_ONLY": 1,
    "REJECT": 0,
}

_MAIN_POOL_TRADABILITY_KEYS: tuple[str, ...] = (
    "long_net30_stress",
    "top_q_adv_capacity",
    "delay1_retention",
    "live_top30_monotonic",
    "industry_crowding",
)
_RIGHT_TAIL_TRADABILITY_KEYS: tuple[str, ...] = (
    "rt_net30",
    "rt_adv_capacity",
)
_AVOIDANCE_TRADABILITY_KEYS: tuple[str, ...] = (
    "avoid_net15",
    "delay1_retention",
)
_BINARY_EVENT_TRADABILITY_KEYS: tuple[str, ...] = (
    "event_avoid_gain",
    "coverage",
    "placebo_cs",
)


def map_v10_track_to_route(track: str) -> str:
    """Map an Alpha-Governor v10 ``FactorTrack`` to a ``strategy-evaluation`` compatible route."""
    route = TRACK_TO_ROUTE.get(str(track))
    if route is None:
        raise ValueError(f"Unsupported v10 track {track!r}; expected one of {sorted(TRACK_TO_ROUTE)}.")
    return route


def _normalize_direction(direction: int, factor_id: str) -> int:
    val = int(direction)
    if val not in (-1, 1):
        raise ValueError(f"Factor {factor_id!r} has invalid direction={direction!r}; expected 1 or -1.")
    return val


def _build_v10_gate6_check(verdict: V10AdmissionVerdict, route: str) -> AdmissionGateCheck:
    """Derive a fail-closed ``gate6_tradability`` check from v10 probe diagnostics."""
    checks = verdict.checks or {}
    if route == "REJECT":
        return AdmissionGateCheck(
            name="gate6_tradability",
            passed=False,
            metric_value=0.0,
            threshold=1.0,
            detail=f"track={verdict.track} rejected",
        )

    if verdict.track == "RIGHT_TAIL_PIT_ALPHA" and all(k in checks for k in _RIGHT_TAIL_TRADABILITY_KEYS):
        required = _RIGHT_TAIL_TRADABILITY_KEYS
    elif route == "MAIN_POOL":
        required = _MAIN_POOL_TRADABILITY_KEYS
    elif verdict.track == "BINARY_EVENT_GATE":
        required = _BINARY_EVENT_TRADABILITY_KEYS
    else:
        required = _AVOIDANCE_TRADABILITY_KEYS

    missing = [k for k in required if k not in checks]
    failed = [k for k in required if not bool(checks.get(k, False))]
    passed = (not missing) and (not failed)
    passed_ratio = (len(required) - len(failed)) / float(len(required)) if required else 0.0
    detail = (
        f"v10 {verdict.track} tradability ok ({','.join(required)})"
        if passed
        else f"v10 {verdict.track} tradability failed: missing={missing}, failed={failed}"
    )
    return AdmissionGateCheck(
        name="gate6_tradability",
        passed=passed,
        metric_value=passed_ratio,
        threshold=1.0,
        detail=detail,
    )


def _verdict_to_factor_result(verdict: V10AdmissionVerdict) -> FactorAdmissionResult:
    route = map_v10_track_to_route(verdict.track)
    admitted = route != "REJECT"
    direction = _normalize_direction(verdict.direction, verdict.factor_id)
    gate6 = _build_v10_gate6_check(verdict, route)

    gates: list[AdmissionGateCheck] = [
        AdmissionGateCheck(
            name=f"v10_{k}",
            passed=bool(ok),
            metric_value=1.0 if ok else 0.0,
            threshold=1.0,
            detail=f"pool={verdict.pool_id}",
        )
        for k, ok in sorted((verdict.checks or {}).items())
    ]
    gates.append(gate6)

    hl = float(verdict.half_life_days) if math.isfinite(verdict.half_life_days) else float("nan")
    return FactorAdmissionResult(
        factor_name=str(verdict.factor_id),
        admitted=admitted,
        route=route,  # type: ignore[arg-type]
        gates=tuple(gates),
        non_overlapping_icir=float(verdict.icir),
        first_half_ic=float(verdict.mean_ic),
        second_half_ic=float(verdict.mean_ic) if verdict.h1_h2_same_sign else -float(verdict.mean_ic),
        half_life_days=hl,
        max_library_corr=float(verdict.max_abs_corr_core),
        lifecycle_state="ACTIVE" if admitted else "RETIRED",
        effective_direction=direction,  # type: ignore[arg-type]
        top_group_cagr=float(verdict.top_q5_net15),
        top_active_excess=float(verdict.top_q5_net30),
        bottom_active_excess=float(verdict.avoid_net15),
        non_overlapping_tstat=float(verdict.nw_tstat),
        non_overlapping_pvalue=float(verdict.p_cs),
    )


def _assemble_batch_result(results: dict[str, FactorAdmissionResult]) -> BatchAdmissionResult:
    ordered = {k: results[k] for k in sorted(results.keys())}
    main_pool = tuple(k for k, r in ordered.items() if r.admitted and r.route == "MAIN_POOL")
    gate_only = tuple(k for k, r in ordered.items() if r.admitted and r.route == "GATE_ONLY")
    entry_overlay = tuple(k for k, r in ordered.items() if r.admitted and r.route == "ENTRY_OVERLAY")
    rejected = tuple(k for k, r in ordered.items() if not r.admitted or r.route == "REJECT")

    summary = pd.DataFrame(
        [
            {
                "factor_name": r.factor_name,
                "admitted": r.admitted,
                "route": r.route,
                "effective_direction": r.effective_direction,
                "non_overlapping_icir": r.non_overlapping_icir,
                "half_life_days": r.half_life_days,
                "max_library_corr": r.max_library_corr,
                "lifecycle_state": r.lifecycle_state,
            }
            for r in ordered.values()
        ]
    )
    return BatchAdmissionResult(
        results=ordered,
        summary=summary,
        main_pool=main_pool,
        gate_only=gate_only,
        entry_overlay=entry_overlay,
        rejected=rejected,
    )


def verdicts_to_batch_admission(
    verdicts: Sequence[V10AdmissionVerdict],
    *,
    pool_id: str | None = None,
    strict_direction_consensus: bool = True,
) -> BatchAdmissionResult:
    """Convert v10 admission verdicts into a ``factor_evaluation.BatchAdmissionResult``.

    Parameters
    ----------
    verdicts : Sequence[V10AdmissionVerdict]
        Output records from ``evaluate_v10_admission``.
    pool_id : str | None, default None
        Optional pool filter (e.g. ``"ZZ800"`` or ``"FULL_A"``). When ``None``,
        verdicts are aggregated across pools per ``factor_id``.
    strict_direction_consensus : bool, default True
        When ``True``, raise ``ValueError`` if a factor is admitted in multiple pools
        with conflicting ``direction`` (+1 vs -1).
    """
    filtered = [v for v in verdicts if pool_id is None or v.pool_id == pool_id]
    grouped: dict[str, list[V10AdmissionVerdict]] = {}
    for v in filtered:
        grouped.setdefault(str(v.factor_id), []).append(v)

    results: dict[str, FactorAdmissionResult] = {}
    for fid in sorted(grouped.keys()):
        items = grouped[fid]
        admitted_items = [v for v in items if map_v10_track_to_route(v.track) != "REJECT"]

        if admitted_items:
            dirs = {_normalize_direction(v.direction, fid) for v in admitted_items}
            if strict_direction_consensus and len(dirs) > 1:
                pool_dirs = sorted((v.pool_id, int(v.direction)) for v in admitted_items)
                raise ValueError(
                    f"Cross-pool direction conflict for admitted factor {fid!r}: {pool_dirs}"
                )
            chosen = max(
                admitted_items,
                key=lambda v: (
                    _ROUTE_PRIORITY[map_v10_track_to_route(v.track)],
                    int(_build_v10_gate6_check(v, map_v10_track_to_route(v.track)).passed),
                    float(v.nw_tstat) if math.isfinite(v.nw_tstat) else -math.inf,
                    float(v.mean_ic) if math.isfinite(v.mean_ic) else -math.inf,
                    str(v.pool_id),
                ),
            )
        else:
            chosen = max(
                items,
                key=lambda v: (
                    float(v.nw_tstat) if math.isfinite(v.nw_tstat) else -math.inf,
                    float(v.mean_ic) if math.isfinite(v.mean_ic) else -math.inf,
                    str(v.pool_id),
                ),
            )
        results[fid] = _verdict_to_factor_result(chosen)

    return _assemble_batch_result(results)


def _score_to_factor_result(score: FactorPoolScore) -> FactorAdmissionResult:
    admitted = bool(score.passed_individual and score.selected_after_dedup)
    route = "MAIN_POOL" if admitted else "REJECT"
    direction = _normalize_direction(score.direction, score.factor_id)
    hl = float(score.half_life_days) if math.isfinite(score.half_life_days) else float("nan")

    # Fail-closed: coarse MiningReport lacks full v10 execution/capacity/delay probes.
    gate6 = AdmissionGateCheck(
        name="gate6_tradability",
        passed=False,
        metric_value=float("nan"),
        threshold=1.0,
        detail=(
            f"pool={score.pool_id}; coarse MiningReport lacks full v10 execution probes "
            "(run evaluate_v10_admission for gate6_pass=True)"
        ),
    )
    gates = (
        AdmissionGateCheck(
            name="mining_funnel_individual",
            passed=bool(score.passed_individual),
            metric_value=float(score.mean_ic),
            threshold=0.0,
            detail=f"pool={score.pool_id}",
        ),
        AdmissionGateCheck(
            name="mining_funnel_dedup",
            passed=bool(score.selected_after_dedup),
            metric_value=1.0 if score.selected_after_dedup else 0.0,
            threshold=1.0,
            detail=f"tier={score.breakthrough_tier}",
        ),
        gate6,
    )
    return FactorAdmissionResult(
        factor_name=str(score.factor_id),
        admitted=admitted,
        route=route,  # type: ignore[arg-type]
        gates=gates,
        non_overlapping_icir=float(score.icir),
        first_half_ic=float(score.h1_ic),
        second_half_ic=float(score.h2_ic),
        half_life_days=hl,
        max_library_corr=float(score.max_abs_corr_core),
        lifecycle_state="ACTIVE" if admitted else "RETIRED",
        effective_direction=direction,  # type: ignore[arg-type]
        top_group_cagr=float(score.top_q_net_excess_cagr),
        non_overlapping_tstat=float(score.nw_tstat),
        non_overlapping_pvalue=float(score.placebo_p_value),
    )


def mining_report_to_batch_admission(
    report: MiningReport,
    *,
    pool_id: str | None = None,
    strict_direction_consensus: bool = True,
) -> BatchAdmissionResult:
    """Convert a v9.2 ``MiningReport`` into a fail-closed ``BatchAdmissionResult``.

    All factors exported from a coarse ``MiningReport`` carry ``gate6_pass=False`` so
    they cannot silently bypass ``strategy-evaluation`` Gate 1 tradability verification
    without running full v10 execution probes.
    """
    filtered = [s for s in report.scores if pool_id is None or s.pool_id == pool_id]
    grouped: dict[str, list[FactorPoolScore]] = {}
    for s in filtered:
        grouped.setdefault(str(s.factor_id), []).append(s)

    results: dict[str, FactorAdmissionResult] = {}
    for fid in sorted(grouped.keys()):
        items = grouped[fid]
        admitted_items = [s for s in items if s.passed_individual and s.selected_after_dedup]
        if admitted_items:
            dirs = {_normalize_direction(s.direction, fid) for s in admitted_items}
            if strict_direction_consensus and len(dirs) > 1:
                pool_dirs = sorted((s.pool_id, int(s.direction)) for s in admitted_items)
                raise ValueError(
                    f"Cross-pool direction conflict for mined factor {fid!r}: {pool_dirs}"
                )
            chosen = max(
                admitted_items,
                key=lambda s: (
                    float(s.nw_tstat) if math.isfinite(s.nw_tstat) else -math.inf,
                    float(s.mean_ic) if math.isfinite(s.mean_ic) else -math.inf,
                    str(s.pool_id),
                ),
            )
        else:
            chosen = max(
                items,
                key=lambda s: (
                    float(s.nw_tstat) if math.isfinite(s.nw_tstat) else -math.inf,
                    float(s.mean_ic) if math.isfinite(s.mean_ic) else -math.inf,
                    str(s.pool_id),
                ),
            )
        results[fid] = _score_to_factor_result(chosen)

    return _assemble_batch_result(results)


def export_v10_factor_manifest(
    source: BatchAdmissionResult | MiningReport | Sequence[V10AdmissionVerdict],
    output_path: str | Path | None = None,
    *,
    pool_id: str | None = None,
    strict_direction_consensus: bool = True,
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
    default_horizon: int = 20,
) -> dict[str, Any]:
    """Export Alpha-Governor admission output as ``factor_manifest/1.0`` via ``factor_evaluation``.

    Strictly delegates JSON construction and atomic file writing to
    ``factor_evaluation.export_admitted_factors_manifest``.
    """
    if isinstance(source, BatchAdmissionResult):
        batch = source
    elif isinstance(source, MiningReport):
        batch = mining_report_to_batch_admission(
            source,
            pool_id=pool_id,
            strict_direction_consensus=strict_direction_consensus,
        )
    else:
        batch = verdicts_to_batch_admission(
            source,
            pool_id=pool_id,
            strict_direction_consensus=strict_direction_consensus,
        )

    return export_admitted_factors_manifest(
        batch,
        output_path=output_path,
        factor_compute_commit=factor_compute_commit,
        factor_evaluation_commit=factor_evaluation_commit,
        generated_at=generated_at,
        default_horizon=default_horizon,
    )


__all__ = [
    "TRACK_TO_ROUTE",
    "export_v10_factor_manifest",
    "map_v10_track_to_route",
    "mining_report_to_batch_admission",
    "verdicts_to_batch_admission",
]
