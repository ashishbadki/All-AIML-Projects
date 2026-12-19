"""Classical numerical root-finding algorithms.

This module intentionally uses only the Python standard library.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

ScalarFunction = Callable[[float], float]


class RootFindingError(Exception):
    """Base exception for root-finding failures."""


class InvalidInputError(RootFindingError, ValueError):
    """Raised when a root-finding argument is invalid."""


class ConvergenceError(RootFindingError):
    """Raised when an algorithm cannot make reliable progress."""


@dataclass(frozen=True, slots=True)
class RootResult:
    """Result returned by a numerical root-finding algorithm."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    method: str
    error_estimate: float


def _validate_function(function: object, name: str = "function") -> ScalarFunction:
    if not callable(function):
        raise InvalidInputError(f"{name} must be callable.")
    return function  # type: ignore[return-value]


def _validate_finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise InvalidInputError(f"{name} must be finite.")
    return result


def _validate_tolerance(value: object, name: str) -> float:
    result = _validate_finite_real(value, name)
    if result <= 0.0:
        raise InvalidInputError(f"{name} must be greater than zero.")
    return result


def _validate_max_iterations(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidInputError("max_iterations must be a positive integer.")
    return value


def _evaluate(function: ScalarFunction, x: float) -> float:
    try:
        value = function(x)
    except (ArithmeticError, ValueError, OverflowError) as exc:
        raise ConvergenceError(f"Function evaluation failed at x={x!r}.") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConvergenceError("The function must return a real numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise ConvergenceError(f"Function returned a non-finite value at x={x!r}.")
    return result


def _make_result(
    root: float,
    value: float,
    iterations: int,
    method: str,
    error_estimate: float,
    converged: bool = True,
) -> RootResult:
    return RootResult(
        root=root,
        function_value=value,
        iterations=iterations,
        converged=converged,
        method=method,
        error_estimate=max(0.0, error_estimate),
    )


def bisection(
    function: ScalarFunction,
    a: float,
    b: float,
    *,
    x_tolerance: float = 1e-10,
    f_tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> RootResult:
    """Find a bracketed root using the bisection method.

    A continuous function with opposite signs at the interval endpoints is
    guaranteed to have at least one root in the interval.
    """
    function = _validate_function(function)
    left = _validate_finite_real(a, "a")
    right = _validate_finite_real(b, "b")
    x_tolerance = _validate_tolerance(x_tolerance, "x_tolerance")
    f_tolerance = _validate_tolerance(f_tolerance, "f_tolerance")
    max_iterations = _validate_max_iterations(max_iterations)

    if left >= right:
        raise InvalidInputError("a must be less than b.")

    f_left = _evaluate(function, left)
    f_right = _evaluate(function, right)

    if abs(f_left) <= f_tolerance:
        return _make_result(left, f_left, 0, "bisection", 0.0)
    if abs(f_right) <= f_tolerance:
        return _make_result(right, f_right, 0, "bisection", 0.0)
    if math.copysign(1.0, f_left) == math.copysign(1.0, f_right):
        raise InvalidInputError("The function values at a and b must have opposite signs.")

    midpoint = left + (right - left) / 2.0
    f_midpoint = _evaluate(function, midpoint)

    for iteration in range(1, max_iterations + 1):
        midpoint = left + (right - left) / 2.0
        f_midpoint = _evaluate(function, midpoint)
        half_width = (right - left) / 2.0

        if abs(f_midpoint) <= f_tolerance or half_width <= x_tolerance:
            return _make_result(
                midpoint, f_midpoint, iteration, "bisection", half_width
            )

        if math.copysign(1.0, f_left) != math.copysign(1.0, f_midpoint):
            right, f_right = midpoint, f_midpoint
        else:
            left, f_left = midpoint, f_midpoint

    raise ConvergenceError(
        f"Bisection did not converge within {max_iterations} iterations."
    )


def newton_raphson(
    function: ScalarFunction,
    derivative: ScalarFunction,
    initial_guess: float,
    *,
    x_tolerance: float = 1e-10,
    f_tolerance: float = 1e-10,
    max_iterations: int = 100,
    derivative_tolerance: float = 1e-14,
) -> RootResult:
    """Find a root using Newton–Raphson iteration."""
    function = _validate_function(function)
    derivative = _validate_function(derivative, "derivative")
    x = _validate_finite_real(initial_guess, "initial_guess")
    x_tolerance = _validate_tolerance(x_tolerance, "x_tolerance")
    f_tolerance = _validate_tolerance(f_tolerance, "f_tolerance")
    derivative_tolerance = _validate_tolerance(
        derivative_tolerance, "derivative_tolerance"
    )
    max_iterations = _validate_max_iterations(max_iterations)

    value = _evaluate(function, x)
    if abs(value) <= f_tolerance:
        return _make_result(x, value, 0, "newton_raphson", 0.0)

    for iteration in range(1, max_iterations + 1):
        slope = _evaluate(derivative, x)
        if abs(slope) <= derivative_tolerance:
            raise ConvergenceError(
                f"Derivative is too close to zero at x={x!r}."
            )

        step = value / slope
        next_x = x - step
        if not math.isfinite(next_x):
            raise ConvergenceError("Newton–Raphson produced a non-finite iterate.")

        next_value = _evaluate(function, next_x)
        if abs(next_value) <= f_tolerance or abs(step) <= x_tolerance:
            return _make_result(
                next_x, next_value, iteration, "newton_raphson", abs(step)
            )

        x, value = next_x, next_value

    raise ConvergenceError(
        f"Newton–Raphson did not converge within {max_iterations} iterations."
    )


def secant(
    function: ScalarFunction,
    x0: float,
    x1: float,
    *,
    x_tolerance: float = 1e-10,
    f_tolerance: float = 1e-10,
    max_iterations: int = 100,
    denominator_tolerance: float = 1e-14,
) -> RootResult:
    """Find a root using the secant method (no derivative required)."""
    function = _validate_function(function)
    previous_x = _validate_finite_real(x0, "x0")
    current_x = _validate_finite_real(x1, "x1")
    x_tolerance = _validate_tolerance(x_tolerance, "x_tolerance")
    f_tolerance = _validate_tolerance(f_tolerance, "f_tolerance")
    denominator_tolerance = _validate_tolerance(
        denominator_tolerance, "denominator_tolerance"
    )
    max_iterations = _validate_max_iterations(max_iterations)

    if previous_x == current_x:
        raise InvalidInputError("x0 and x1 must be different.")

    previous_value = _evaluate(function, previous_x)
    current_value = _evaluate(function, current_x)

    if abs(previous_value) <= f_tolerance:
        return _make_result(previous_x, previous_value, 0, "secant", 0.0)
    if abs(current_value) <= f_tolerance:
        return _make_result(current_x, current_value, 0, "secant", 0.0)

    for iteration in range(1, max_iterations + 1):
        denominator = current_value - previous_value
        scale = max(1.0, abs(current_value), abs(previous_value))
        if abs(denominator) <= denominator_tolerance * scale:
            raise ConvergenceError("Secant denominator is too close to zero.")

        step = current_value * (current_x - previous_x) / denominator
        next_x = current_x - step
        if not math.isfinite(next_x):
            raise ConvergenceError("Secant method produced a non-finite iterate.")

        next_value = _evaluate(function, next_x)
        if abs(next_value) <= f_tolerance or abs(step) <= x_tolerance:
            return _make_result(
                next_x, next_value, iteration, "secant", abs(step)
            )

        previous_x, previous_value = current_x, current_value
        current_x, current_value = next_x, next_value

    raise ConvergenceError(
        f"Secant method did not converge within {max_iterations} iterations."
    )


__all__ = [
    "ConvergenceError",
    "InvalidInputError",
    "RootFindingError",
    "RootResult",
    "bisection",
    "newton_raphson",
    "secant",
]
