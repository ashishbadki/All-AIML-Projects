"""Small, dependency-free tools for numerical error analysis."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def absolute_error(approximation: float, exact: float) -> float:
    """Return ``|approximation - exact|``."""
    return abs(_real(approximation, "approximation") - _real(exact, "exact"))


def relative_error(approximation: float, exact: float) -> float:
    """Return absolute error relative to a non-zero exact value."""
    exact = _real(exact, "exact")
    if exact == 0.0:
        raise ValueError("relative error is undefined when exact is zero")
    return absolute_error(approximation, exact) / abs(exact)


def floating_point_spacing(value: float) -> float:
    """Return the distance to the next representable float toward ``+inf``."""
    value = _real(value, "value")
    return math.nextafter(value, math.inf) - value


def condition_number(value: float, derivative: float) -> float:
    """Return scalar relative condition number ``|x f'(x) / f(x)|``.

    ``value`` is ``f(x)`` and ``derivative`` is ``x*f'(x)``; passing the latter
    directly keeps the routine useful where ``x`` is not explicitly available.
    """
    value = _real(value, "value")
    derivative = _real(derivative, "derivative")
    if value == 0.0:
        return math.inf
    return abs(derivative / value)


def error_bound(terms: Sequence[float]) -> float:
    """Return a conservative bound formed by summing non-negative bounds."""
    if not isinstance(terms, Sequence) or not terms:
        raise ValueError("terms must be a non-empty sequence")
    checked = [_real(term, "bound") for term in terms]
    if any(term < 0.0 for term in checked):
        raise ValueError("error bounds must be non-negative")
    return math.fsum(checked)


def richardson_extrapolation(
    coarse: float, fine: float, order: int, *, ratio: float = 2.0
) -> float:
    """Extrapolate estimates whose leading error is proportional to ``h**order``."""
    coarse, fine = _real(coarse, "coarse"), _real(fine, "fine")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    ratio = _real(ratio, "ratio")
    if ratio <= 1.0:
        raise ValueError("ratio must be greater than one")
    denominator = ratio**order - 1.0
    return fine + (fine - coarse) / denominator


def convergence_order(errors: Sequence[float]) -> float:
    """Estimate order from three successive positive errors at halved steps."""
    if not isinstance(errors, Sequence) or len(errors) != 3:
        raise ValueError("errors must contain exactly three values")
    first, second, third = (_real(error, "error") for error in errors)
    if first <= 0.0 or second <= 0.0 or third <= 0.0:
        raise ValueError("errors must be positive")
    first_ratio, second_ratio = first / second, second / third
    if first_ratio == 1.0 or second_ratio == 1.0:
        raise ValueError("successive errors must differ")
    # Errors correspond to successively halved steps; average both observed
    # orders to reduce roundoff sensitivity.
    return (math.log2(first_ratio) + math.log2(second_ratio)) / 2.0


def estimate_limit(
    function: Callable[[float], float], x: float, *, initial_step: float = 0.1,
    iterations: int = 8,
) -> float:
    """Estimate a two-sided limit using successively refined central samples."""
    if not callable(function):
        raise TypeError("function must be callable")
    x, step = _real(x, "x"), _real(initial_step, "initial_step")
    if step <= 0.0 or isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("initial_step must be positive and iterations must be positive")
    estimates: list[float] = []
    for _ in range(iterations):
        left, right = function(x - step), function(x + step)
        estimates.append((_real(left, "function result") + _real(right, "function result")) / 2.0)
        step /= 2.0
    return estimates[-1] if len(estimates) == 1 else richardson_extrapolation(estimates[-2], estimates[-1], 2)
