"""Interpolation algorithms for one-dimensional data."""

from .interpolation import (
    CubicSpline,
    lagrange_interpolate,
    linear_interpolate,
    newton_coefficients,
    newton_evaluate,
    polynomial_interpolate,
)

__all__ = [
    "CubicSpline", "lagrange_interpolate", "linear_interpolate",
    "newton_coefficients", "newton_evaluate", "polynomial_interpolate",
]
