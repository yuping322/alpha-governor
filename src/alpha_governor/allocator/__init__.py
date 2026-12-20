"""Group allocation, unified v8.1 slow governance, and cross-sectional alpha combination."""

from .baseline import FixedEqualWeightBaseline
from .combiner import AllocatorConfig, DynamicGroupAllocator
from .v8_governor import (
    AsymmetricGovernorV8,
    V8ExecutionConfig,
    V8GovernorConfig,
    apply_bond_etf_overlay,
    apply_futures_hedge_overlay,
    build_buffered_weights_v8,
    build_static9_invvol_ir_weights,
    compute_shrunk_ir,
    project_capped_weights,
    resolve_family_map,
)

__all__ = [
    "AllocatorConfig",
    "AsymmetricGovernorV8",
    "DynamicGroupAllocator",
    "FixedEqualWeightBaseline",
    "V8ExecutionConfig",
    "V8GovernorConfig",
    "apply_bond_etf_overlay",
    "apply_futures_hedge_overlay",
    "build_buffered_weights_v8",
    "build_static9_invvol_ir_weights",
    "compute_shrunk_ir",
    "project_capped_weights",
    "resolve_family_map",
]
