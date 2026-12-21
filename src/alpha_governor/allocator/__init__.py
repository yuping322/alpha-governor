"""Group allocation, unified v8.1 slow governance, v9 cluster-aware governance, and alpha combination."""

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
from .v9_cluster_governor import (
    ClusterAwareGovernorV9,
    V9ExecutionConfig,
    V9GovernorConfig,
    build_buffered_weights_v9,
    compute_aligned_factor_excess,
)
from .weights import (
    ClusterWeightResult,
    apply_crowding_discount,
    cluster_capped_weights,
    compute_correlation_penalty,
    shrunk_ir_weights,
)

__all__ = [
    "AllocatorConfig",
    "AsymmetricGovernorV8",
    "ClusterAwareGovernorV9",
    "ClusterWeightResult",
    "DynamicGroupAllocator",
    "FixedEqualWeightBaseline",
    "V8ExecutionConfig",
    "V8GovernorConfig",
    "V9ExecutionConfig",
    "V9GovernorConfig",
    "apply_bond_etf_overlay",
    "apply_crowding_discount",
    "apply_futures_hedge_overlay",
    "build_buffered_weights_v8",
    "build_buffered_weights_v9",
    "build_static9_invvol_ir_weights",
    "cluster_capped_weights",
    "compute_aligned_factor_excess",
    "compute_correlation_penalty",
    "compute_shrunk_ir",
    "project_capped_weights",
    "resolve_family_map",
    "shrunk_ir_weights",
]
