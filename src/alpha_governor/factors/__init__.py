"""Factor definitions, base abstractions, registry, and strictly causal MultiIndex operators."""

from alpha_governor.factors.base import (
    BaseFactor,
    FactorSpec,
    cs_rank,
    cs_zscore,
    ind_neutralize,
    ts_autocorr,
    ts_corr,
    ts_decay_linear,
    ts_delta,
    ts_max,
    ts_mean,
    ts_skew,
    ts_std,
    ts_sum,
)
from alpha_governor.factors.registry import FactorRegistry

__all__ = [
    "FactorSpec",
    "BaseFactor",
    "FactorRegistry",
    "cs_rank",
    "cs_zscore",
    "ind_neutralize",
    "ts_mean",
    "ts_std",
    "ts_delta",
    "ts_sum",
    "ts_max",
    "ts_corr",
    "ts_skew",
    "ts_autocorr",
    "ts_decay_linear",
]
