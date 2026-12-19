"""Error analysis and convergence utilities."""

from .numerical_analysis import (
    absolute_error,
    condition_number,
    convergence_order,
    error_bound,
    floating_point_spacing,
    relative_error,
    richardson_extrapolation,
)

__all__ = [
    "absolute_error", "condition_number", "convergence_order", "error_bound",
    "floating_point_spacing", "relative_error", "richardson_extrapolation",
]
