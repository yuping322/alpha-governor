"""Data layer for Alpha Governor: PIT snapshots and synthetic A-share demo panel."""

from .snapshot import (
    DataSnapshot,
    compute_forward_returns,
    slice_known_forward_returns,
)
from .synthetic_demo import generate_synthetic_panel

__all__ = [
    "DataSnapshot",
    "compute_forward_returns",
    "slice_known_forward_returns",
    "generate_synthetic_panel",
]
