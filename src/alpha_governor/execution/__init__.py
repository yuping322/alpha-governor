"""Dual-cap buffered basket construction, multi-horizon execution, and buy-side overlay."""

from .dual_cap_basket import (
    DEFAULT_INDUSTRY_LABEL,
    DualCapBasketConfig,
    WeightingMode,
    build_dual_cap_buffered_basket,
    half_life_sell_buffer_pct,
    project_dual_group_weight_caps,
)
from .multi_horizon import (
    DualHorizonStaggeredExecutor,
    SleeveExecutionConfig,
    build_static_hybrid_executor,
)
from .overlay import ExecutionOverlay1d

__all__ = [
    "DEFAULT_INDUSTRY_LABEL",
    "DualCapBasketConfig",
    "DualHorizonStaggeredExecutor",
    "ExecutionOverlay1d",
    "SleeveExecutionConfig",
    "WeightingMode",
    "build_dual_cap_buffered_basket",
    "build_static_hybrid_executor",
    "half_life_sell_buffer_pct",
    "project_dual_group_weight_caps",
]
