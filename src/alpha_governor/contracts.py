"""Shared strict boundary contracts for Alpha-Governor v11.1 and factor_manifest/1.0.

Zero hard dependency on external evaluation packages (stdlib only).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION_MANIFEST_V1 = "factor_manifest/1.0"
SCHEMA_VERSION_MANIFEST_V1_1 = "factor_manifest/1.1"
ALLOWED_MANIFEST_SCHEMAS: tuple[str, ...] = (
    SCHEMA_VERSION_MANIFEST_V1,
    SCHEMA_VERSION_MANIFEST_V1_1,
)

AdmittedRoute = Literal[
    "MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REGIME_SCOPED", "CONDITIONAL_REGIME"
]
RegimeAffinity = Literal[-1, 0, 1]
RegimeLabel = Literal["RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS"]
GateOp = Literal[">=", ">", "<=", "<"]
NeutralizeMode = Literal["none", "ward_cluster", "industry_cluster_blend"]

_ADMITTED_ROUTES: frozenset[str] = frozenset(
    {"MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REGIME_SCOPED", "CONDITIONAL_REGIME"}
)
_VALID_REGIME_LABELS: frozenset[str] = frozenset({"RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS"})
_VALID_GATE_OPS: frozenset[str] = frozenset({">=", ">", "<=", "<"})
_VALID_NEUTRALIZE_MODES: frozenset[str] = frozenset(
    {"none", "ward_cluster", "industry_cluster_blend"}
)
_REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "schema_version",
    "factor_compute_commit",
    "factor_evaluation_commit",
    "generated_at",
    "factors",
)
_REQUIRED_FACTOR_KEYS: tuple[str, ...] = (
    "route",
    "direction",
    "best_horizon",
    "gate6_pass",
)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty str; got {value!r}")
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number; got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite; got {value!r}")
    return out


def _require_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int (not bool); got {value!r}")
    return value


def _require_regime_affinity(value: Any, field_name: str = "regime_affinity") -> RegimeAffinity:
    val = _require_strict_int(value, field_name)
    if val not in (-1, 0, 1):
        raise ValueError(f"{field_name} must be in {{-1, 0, 1}}; got {val!r}")
    return val  # type: ignore[return-value]


@dataclass(frozen=True)
class FactorMeta:
    """Strict factor metadata contract for Alpha-Governor v11.1."""

    factor_id: str
    family: str
    half_life_days: float = 20.0
    base_weight: float = 1.0
    regime_affinity: RegimeAffinity = 0
    allowed_pools: frozenset[str] = frozenset()
    neutralize_mode: NeutralizeMode = "industry_cluster_blend"
    route: AdmittedRoute = "MAIN_POOL"
    direction: Literal[-1, 1] = 1
    gate6_pass: bool = False
    target_regimes: frozenset[str] = frozenset()
    conditional_icir_by_regime: Mapping[str, float] | None = None
    off_regime_floor_ic: float | None = None
    valid_regime: str = ""
    eval_window_days: int = 0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.factor_id, "factor_id")
        _require_non_empty_str(self.family, "family")
        hl = _require_finite_float(self.half_life_days, "half_life_days")
        if hl <= 0.0:
            raise ValueError(f"half_life_days must be > 0; got {hl!r}")
        object.__setattr__(self, "half_life_days", hl)

        bw = _require_finite_float(self.base_weight, "base_weight")
        if bw < 0.0:
            raise ValueError(f"base_weight must be >= 0; got {bw!r}")
        object.__setattr__(self, "base_weight", bw)

        _require_regime_affinity(self.regime_affinity, "regime_affinity")

        if isinstance(self.allowed_pools, (str, bytes)):
            raise TypeError(
                f"allowed_pools must be a collection of pool IDs, not {type(self.allowed_pools).__name__}"
            )
        pools = frozenset(self.allowed_pools)
        for p in pools:
            _require_non_empty_str(p, "allowed_pools entry")
        object.__setattr__(self, "allowed_pools", pools)

        if self.neutralize_mode not in _VALID_NEUTRALIZE_MODES:
            raise ValueError(
                f"neutralize_mode must be one of {sorted(_VALID_NEUTRALIZE_MODES)}; "
                f"got {self.neutralize_mode!r}"
            )
        if self.route not in _ADMITTED_ROUTES:
            raise ValueError(
                f"route must be one of {sorted(_ADMITTED_ROUTES)}; got {self.route!r}"
            )
        d = _require_strict_int(self.direction, "direction")
        if d not in (-1, 1):
            raise ValueError(f"direction must be -1 or 1; got {d!r}")
        if not isinstance(self.gate6_pass, bool):
            raise TypeError(f"gate6_pass must be a bool; got {self.gate6_pass!r}")

        if isinstance(self.target_regimes, (str, bytes)):
            raise TypeError(
                f"target_regimes must be a collection of regime labels, not {type(self.target_regimes).__name__}"
            )
        for r in self.target_regimes:
            if not isinstance(r, str):
                raise TypeError(f"target_regimes entries must be str; got {r!r}")
        t_regs = frozenset(r.strip().upper() for r in self.target_regimes if r.strip())
        object.__setattr__(self, "target_regimes", t_regs)

        if self.conditional_icir_by_regime is not None:
            if not isinstance(self.conditional_icir_by_regime, Mapping):
                raise TypeError(
                    "conditional_icir_by_regime must be a Mapping; "
                    f"got {type(self.conditional_icir_by_regime).__name__}"
                )
            cleaned_icir: dict[str, float] = {}
            for k, v in self.conditional_icir_by_regime.items():
                if v is not None:
                    cleaned_icir[str(k).strip().upper()] = _require_finite_float(
                        v, f"conditional_icir_by_regime[{k!r}]"
                    )
            object.__setattr__(self, "conditional_icir_by_regime", cleaned_icir)

        if not isinstance(self.valid_regime, str):
            raise TypeError(f"valid_regime must be a str; got {self.valid_regime!r}")
        ew = _require_strict_int(self.eval_window_days, "eval_window_days")
        if ew < 0:
            raise ValueError(f"eval_window_days must be >= 0; got {ew!r}")
        if self.off_regime_floor_ic is not None:
            object.__setattr__(
                self,
                "off_regime_floor_ic",
                _require_finite_float(self.off_regime_floor_ic, "off_regime_floor_ic"),
            )

    def is_allowed_in_pool(self, pool_id: str) -> bool:
        """Return True if factor is permitted in ``pool_id`` (empty allowlist = unrestricted)."""
        return not self.allowed_pools or pool_id in self.allowed_pools


@dataclass(frozen=True)
class RegimeState:
    """Point-in-time market regime snapshot consumed by the unified governor.

    Backward-compatible with v11.0 (``mkt_vol_z``, ``shibor_z``, ``crowding_pct``)
    while supporting v11.1 4-axis causal A-share regime state and bounded tilts.
    """

    mkt_vol_z: float | None = None
    shibor_z: float | None = None
    crowding_pct: float | None = None
    breadth_z: float | None = None
    size_spread_z: float | None = None
    concentration_z: float | None = None
    vol_ts_z: float | None = None
    label: RegimeLabel = "NEUTRAL"
    gross_tilt: float = 1.0
    size_tilt: float = 1.0

    def __post_init__(self) -> None:
        for fname in (
            "mkt_vol_z",
            "shibor_z",
            "breadth_z",
            "size_spread_z",
            "concentration_z",
            "vol_ts_z",
        ):
            val = getattr(self, fname)
            if val is not None:
                object.__setattr__(self, fname, _require_finite_float(val, fname))

        if self.crowding_pct is not None:
            cp = _require_finite_float(self.crowding_pct, "crowding_pct")
            if not (0.0 <= cp <= 1.0):
                raise ValueError(f"crowding_pct must be in [0.0, 1.0]; got {cp!r}")
            object.__setattr__(self, "crowding_pct", cp)

        if self.label not in _VALID_REGIME_LABELS:
            raise ValueError(
                f"label must be one of {sorted(_VALID_REGIME_LABELS)}; got {self.label!r}"
            )

        gt = _require_finite_float(self.gross_tilt, "gross_tilt")
        if not (0.70 <= gt <= 1.30):
            raise ValueError(f"gross_tilt must be bounded in [0.70, 1.30]; got {gt!r}")
        object.__setattr__(self, "gross_tilt", gt)

        st = _require_finite_float(self.size_tilt, "size_tilt")
        if not (0.70 <= st <= 1.30):
            raise ValueError(f"size_tilt must be bounded in [0.70, 1.30]; got {st!r}")
        object.__setattr__(self, "size_tilt", st)

    @property
    def has_four_axis_state(self) -> bool:
        """A partial or absent observation cannot activate conditional factors."""
        return all(
            x is not None
            for x in (self.breadth_z, self.size_spread_z, self.concentration_z, self.vol_ts_z)
        )


@dataclass(frozen=True)
class BinaryGateRule:
    """Hard pre-filter rule for zero-inflated event risks."""

    factor_id: str
    threshold: float
    op: GateOp = ">="

    def __post_init__(self) -> None:
        _require_non_empty_str(self.factor_id, "factor_id")
        object.__setattr__(
            self, "threshold", _require_finite_float(self.threshold, "threshold")
        )
        if self.op not in _VALID_GATE_OPS:
            raise ValueError(
                f"op must be one of {sorted(_VALID_GATE_OPS)}; got {self.op!r}"
            )


@dataclass(frozen=True)
class ContinuousAvoidGateRule:
    """Continuous bottom/top-tail exclusion rule for Stage-1 pre-filtering."""

    factor_id: str
    drop_pct: float = 0.15
    drop_high_tail: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.factor_id, "factor_id")
        dp = _require_finite_float(self.drop_pct, "drop_pct")
        if not (0.0 < dp < 1.0):
            raise ValueError(f"drop_pct must be in (0.0, 1.0); got {dp!r}")
        object.__setattr__(self, "drop_pct", dp)
        if not isinstance(self.drop_high_tail, bool):
            raise TypeError(
                f"drop_high_tail must be a bool; got {self.drop_high_tail!r}"
            )



def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed in manifest: {token!r}")


def _reject_non_finite_values(obj: Any, path: str = "manifest") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not allowed in {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _reject_non_finite_values(v, f"{path}[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _reject_non_finite_values(v, f"{path}[{i}]")


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a ``factor_manifest`` payload.

    Excludes ``manifest_sha256`` itself and matches
    ``factor_evaluation.admission.compute_manifest_sha256`` byte-for-byte.
    """
    if not isinstance(manifest, Mapping):
        raise TypeError(f"manifest must be a Mapping; got {type(manifest).__name__}")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _manifest_origin_errors(raw: Mapping[str, Any]) -> list[str]:
    """Check provenance independently of content integrity, including legacy short SHAs."""
    errors: list[str] = []
    for key in ("factor_compute_commit", "factor_evaluation_commit"):
        value = raw.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", value) or not value.strip("0"):
            errors.append(f"{key} must be a nonzero Git commit (7-40 hexadecimal characters)")
    stamp = raw.get("generated_at")
    try:
        if not isinstance(stamp, str) or "T" not in stamp:
            raise ValueError
        parsed = datetime.fromisoformat(stamp.removesuffix("Z") + ("+00:00" if stamp.endswith("Z") else ""))
        if parsed.utcoffset() is None:
            raise ValueError
    except ValueError:
        errors.append("generated_at must be an ISO 8601 timestamp with a UTC offset")
    return errors


def load_factor_metas_from_manifest(
    path_or_dict: str | Path | Mapping[str, Any],
    pool_id: str | None = None,
    default_regime_affinity: RegimeAffinity = 0,
    *,
    family_map: Mapping[str, str] | None = None,
    base_weight_map: Mapping[str, float] | None = None,
    regime_affinity_map: Mapping[str, RegimeAffinity] | None = None,
    neutralize_mode_map: Mapping[str, NeutralizeMode] | None = None,
    default_family: str = "unclassified",
    default_neutralize_mode: NeutralizeMode = "industry_cluster_blend",
    allowed_routes: Collection[AdmittedRoute] | None = None,
    require_gate6_pass: bool = False,
    verify_sha256: bool = True,
    require_sha256: bool | None = None,
) -> list[FactorMeta]:
    """Parse and strictly validate a ``factor_manifest/1.0`` artifact into ``FactorMeta`` objects."""
    _require_regime_affinity(default_regime_affinity, "default_regime_affinity")
    if pool_id is not None:
        _require_non_empty_str(pool_id, "pool_id")
    if not isinstance(require_gate6_pass, bool):
        raise TypeError(f"require_gate6_pass must be a bool; got {require_gate6_pass!r}")
    if not isinstance(verify_sha256, bool):
        raise TypeError(f"verify_sha256 must be a bool; got {verify_sha256!r}")
    if require_sha256 is not None and not isinstance(require_sha256, bool):
        raise TypeError(f"require_sha256 must be a bool; got {require_sha256!r}")

    if require_sha256 and not verify_sha256:
        raise ValueError("require_sha256=True cannot be combined with verify_sha256=False")

    if isinstance(path_or_dict, (str, Path)):
        raw_text = Path(path_or_dict).read_text(encoding="utf-8")
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    elif isinstance(path_or_dict, Mapping):
        _reject_non_finite_values(path_or_dict)
        data = dict(path_or_dict)
    else:
        raise TypeError(
            "path_or_dict must be a str, Path, or Mapping; "
            f"got {type(path_or_dict).__name__}"
        )

    if not isinstance(data, Mapping):
        raise TypeError(f"Manifest root must be a JSON object; got {type(data).__name__}")

    missing_top = [k for k in _REQUIRED_MANIFEST_KEYS if k not in data]
    if missing_top:
        raise ValueError(f"Manifest missing required top-level keys: {missing_top}")

    schema_ver = data["schema_version"]
    if not isinstance(schema_ver, str) or schema_ver not in ALLOWED_MANIFEST_SCHEMAS:
        raise ValueError(
            f"Unsupported schema_version {schema_ver!r}; "
            f"expected one of {ALLOWED_MANIFEST_SCHEMAS}"
        )

    if verify_sha256:
        if "manifest_sha256" in data:
            digest = data["manifest_sha256"]
            expected = compute_manifest_sha256(data)
            if not isinstance(digest, str) or not digest.strip() or digest != expected:
                raise ValueError(
                    f"manifest_sha256 tamper mismatch: got {digest!r}, expected {expected!r}"
                )
        elif require_sha256:
            raise ValueError("Manifest missing required 'manifest_sha256' digest")

    for str_key in ("factor_compute_commit", "factor_evaluation_commit", "generated_at"):
        if not isinstance(data[str_key], str):
            raise TypeError(
                f"Manifest field {str_key!r} must be a str; got {type(data[str_key]).__name__}"
            )

    factors_raw = data["factors"]
    if not isinstance(factors_raw, Mapping):
        raise TypeError(
            f"Manifest field 'factors' must be an object/mapping; "
            f"got {type(factors_raw).__name__}"
        )

    route_filter: frozenset[str] | None = None
    if allowed_routes is not None:
        if isinstance(allowed_routes, (str, bytes)):
            raise TypeError(
                f"allowed_routes must be a collection of route names, not {type(allowed_routes).__name__}"
            )
        unknown = sorted({r for r in allowed_routes if r not in _ADMITTED_ROUTES})
        if unknown:
            raise ValueError(
                f"Invalid allowed_routes entries: {unknown}; "
                f"expected subset of {sorted(_ADMITTED_ROUTES)}"
            )
        route_filter = frozenset(allowed_routes)

    allowed_pools = frozenset({pool_id}) if pool_id is not None else frozenset()
    metas: list[FactorMeta] = []

    for fid_raw, entry in sorted(factors_raw.items(), key=lambda kv: str(kv[0])):
        fid = _require_non_empty_str(fid_raw, "factor_id")
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"Manifest entry for factor {fid!r} must be a mapping; "
                f"got {type(entry).__name__}"
            )
        missing_keys = [k for k in _REQUIRED_FACTOR_KEYS if k not in entry]
        if missing_keys:
            raise ValueError(
                f"Manifest entry for factor {fid!r} missing required keys: {missing_keys}"
            )

        route = entry["route"]
        if not isinstance(route, str) or route not in _ADMITTED_ROUTES:
            raise ValueError(
                f"Factor {fid!r} has invalid route {route!r}; "
                f"expected one of {sorted(_ADMITTED_ROUTES)}"
            )

        direction = _require_strict_int(entry["direction"], f"{fid}.direction")
        if direction not in (-1, 1):
            raise ValueError(
                f"Factor {fid!r} has invalid direction {direction!r}; expected -1 or 1"
            )

        best_horizon = _require_strict_int(entry["best_horizon"], f"{fid}.best_horizon")
        if best_horizon < 1:
            raise ValueError(
                f"Factor {fid!r} has invalid best_horizon {best_horizon!r}; expected >= 1"
            )

        gate6_pass = entry["gate6_pass"]
        if not isinstance(gate6_pass, bool):
            raise TypeError(
                f"Factor {fid!r} has non-bool gate6_pass {gate6_pass!r}"
            )

        if "eval_window_days" in entry and _require_strict_int(entry["eval_window_days"], "eval_window_days") < 1:
            raise ValueError("eval_window_days must be >= 1")
        if route == "REGIME_SCOPED" or "valid_regime" in entry:
            if not isinstance(entry.get("valid_regime"), str):
                raise TypeError("valid_regime must be a string")
            _require_non_empty_str(entry["valid_regime"], "valid_regime")
        if route == "MAIN_POOL" and not gate6_pass:
            continue
        if route_filter is not None and route not in route_filter:
            continue
        if require_gate6_pass and not gate6_pass:
            continue

        manifest_family = entry.get("family")
        if family_map and fid in family_map:
            family = family_map[fid]
        elif manifest_family is not None:
            family = _require_non_empty_str(manifest_family, f"{fid}.family")
        else:
            family = default_family

        manifest_bw = entry.get("base_weight")
        if base_weight_map and fid in base_weight_map:
            base_weight = base_weight_map[fid]
        elif manifest_bw is not None:
            base_weight = _require_finite_float(manifest_bw, f"{fid}.base_weight")
            if base_weight < 0.0:
                raise ValueError(
                    f"Factor {fid!r} has invalid base_weight {base_weight!r}; expected >= 0"
                )
        else:
            base_weight = (
                1.0 if route in ("MAIN_POOL", "REGIME_SCOPED", "CONDITIONAL_REGIME") else 0.0
            )

        manifest_affinity = entry.get("regime_affinity")
        if regime_affinity_map and fid in regime_affinity_map:
            regime_affinity = regime_affinity_map[fid]
        elif manifest_affinity is not None:
            regime_affinity = _require_regime_affinity(manifest_affinity, f"{fid}.regime_affinity")
        else:
            regime_affinity = default_regime_affinity

        manifest_neut = entry.get("neutralize_mode")
        if neutralize_mode_map and fid in neutralize_mode_map:
            neutralize_mode = neutralize_mode_map[fid]
        elif manifest_neut is not None:
            if not isinstance(manifest_neut, str) or manifest_neut not in _VALID_NEUTRALIZE_MODES:
                raise ValueError(
                    f"Factor {fid!r} has invalid neutralize_mode {manifest_neut!r}; "
                    f"expected one of {sorted(_VALID_NEUTRALIZE_MODES)}"
                )
            neutralize_mode = manifest_neut  # type: ignore[assignment]
        else:
            neutralize_mode = default_neutralize_mode

        manifest_hl = entry.get("half_life_days")
        if manifest_hl is not None:
            half_life_days = _require_finite_float(manifest_hl, f"{fid}.half_life_days")
            if half_life_days <= 0.0:
                raise ValueError(
                    f"Factor {fid!r} has invalid half_life_days {half_life_days!r}; expected > 0"
                )
        else:
            half_life_days = float(best_horizon)

        if pool_id is not None:
            entry_pools = allowed_pools
        else:
            raw_pools = entry.get("allowed_pools")
            if raw_pools is None:
                entry_pools = frozenset()
            elif isinstance(raw_pools, (str, bytes)) or not isinstance(raw_pools, Collection):
                raise TypeError(f"Factor {fid!r} allowed_pools must be a collection of pool IDs")
            else:
                entry_pools = frozenset(
                    _require_non_empty_str(p, f"{fid}.allowed_pools entry") for p in raw_pools
                )

        raw_targets = entry.get("target_regimes")
        target_regimes: frozenset[str]
        if "target_regimes" not in entry:
            target_regimes = frozenset()
        elif not isinstance(raw_targets, list):
            raise TypeError(f"Factor {fid!r} target_regimes must be a list/collection")
        else:
            cleaned_targets: list[str] = []
            for r in raw_targets:
                if not isinstance(r, str):
                    raise TypeError(f"Factor {fid!r} target_regimes entries must be str; got {r!r}")
                if not r.strip():
                    raise ValueError(f"Factor {fid!r} target_regimes entries must be non-empty")
                cleaned_targets.append(r.strip().upper())
            target_regimes = frozenset(cleaned_targets)
        if route == "CONDITIONAL_REGIME" and not target_regimes:
            raise ValueError(f"Factor {fid!r} requires non-empty target_regimes")

        cond_icir = entry.get("conditional_icir_by_regime")
        if cond_icir is not None and not isinstance(cond_icir, Mapping):
            raise ValueError(f"Factor {fid!r} conditional_icir_by_regime must be a mapping")

        off_floor = entry.get("off_regime_floor_ic")
        raw_valid_regime = entry.get("valid_regime")

        metas.append(
            FactorMeta(
                factor_id=fid,
                family=family,
                half_life_days=half_life_days,
                base_weight=base_weight,
                regime_affinity=regime_affinity,
                allowed_pools=entry_pools,
                neutralize_mode=neutralize_mode,
                route=route,  # type: ignore[arg-type]
                direction=direction,  # type: ignore[arg-type]
                gate6_pass=gate6_pass,
                target_regimes=target_regimes,
                conditional_icir_by_regime=cond_icir,
                off_regime_floor_ic=off_floor,
                valid_regime=(
                    ""
                    if raw_valid_regime is None
                    else (
                        raw_valid_regime
                        if isinstance(raw_valid_regime, str)
                        else (_ for _ in ()).throw(
                            TypeError(
                                f"Factor {fid!r} valid_regime must be a str; got {raw_valid_regime!r}"
                            )
                        )
                    )
                ),
                eval_window_days=(
                    _require_strict_int(
                        entry["eval_window_days"], f"factors[{fid!r}].eval_window_days"
                    )
                    if entry.get("eval_window_days") is not None
                    else 0
                ),
            )
        )

    if (verify_sha256 and require_sha256 is None and schema_ver == SCHEMA_VERSION_MANIFEST_V1_1
            and "manifest_sha256" not in data):
        raise ValueError("Manifest missing required manifest_sha256 digest")
    if origin_errors := _manifest_origin_errors(data):
        raise ValueError("Invalid manifest provenance: " + ", ".join(origin_errors))
    return metas


__all__ = [
    "ALLOWED_MANIFEST_SCHEMAS",
    "SCHEMA_VERSION_MANIFEST_V1",
    "SCHEMA_VERSION_MANIFEST_V1_1",
    "AdmittedRoute",
    "BinaryGateRule",
    "ContinuousAvoidGateRule",
    "FactorMeta",
    "GateOp",
    "NeutralizeMode",
    "RegimeAffinity",
    "RegimeLabel",
    "RegimeState",
    "compute_manifest_sha256",
    "load_factor_metas_from_manifest",
]
