"""Root finding, optimization, and numerical methods."""

from .numerical_methods import (
    OptimizationResult,
    adam,
    bfgs,
    coordinate_descent,
    gradient_descent,
    nesterov_accelerated_gradient,
    newton_optimization,
)
from .root_finding import RootResult, bisection, newton_raphson, secant

__all__ = [
    "OptimizationResult",
    "RootResult",
    "adam",
    "bfgs",
    "bisection",
    "coordinate_descent",
    "gradient_descent",
    "nesterov_accelerated_gradient",
    "newton_optimization",
    "newton_raphson",
    "secant",
]
