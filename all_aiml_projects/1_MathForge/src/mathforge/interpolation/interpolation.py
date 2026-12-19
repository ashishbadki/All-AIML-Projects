"""Validated one-dimensional interpolation without third-party dependencies."""
from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Extrapolation = Literal["allow", "raise", "clamp"]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _points(x: Sequence[float], y: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not isinstance(x, Sequence) or not isinstance(y, Sequence) or len(x) != len(y) or not x:
        raise ValueError("x and y must be non-empty sequences of equal length")
    xs = tuple(_number(value, "x value") for value in x)
    ys = tuple(_number(value, "y value") for value in y)
    if len(set(xs)) != len(xs):
        raise ValueError("x values must be distinct")
    return xs, ys


def _apply_policy(value: float, xs: Sequence[float], policy: Extrapolation) -> float:
    if policy not in ("allow", "raise", "clamp"):
        raise ValueError("extrapolation must be 'allow', 'raise', or 'clamp'")
    lower, upper = min(xs), max(xs)
    if lower <= value <= upper or policy == "allow":
        return value
    if policy == "clamp":
        return min(max(value, lower), upper)
    raise ValueError("query is outside the interpolation domain")


def linear_interpolate(
    x: Sequence[float], y: Sequence[float], value: float, *, extrapolation: Extrapolation = "raise"
) -> float:
    """Linearly interpolate sorted or unsorted data, with explicit extrapolation."""
    xs, ys = _points(x, y)
    if len(xs) < 2:
        raise ValueError("linear interpolation requires at least two points")
    value = _apply_policy(_number(value, "value"), xs, extrapolation)
    ordered = sorted(zip(xs, ys))
    sorted_x, sorted_y = zip(*ordered)
    index = max(0, min(len(sorted_x) - 2, bisect.bisect_right(sorted_x, value) - 1))
    x0, x1, y0, y1 = sorted_x[index], sorted_x[index + 1], sorted_y[index], sorted_y[index + 1]
    return y0 + (value - x0) * (y1 - y0) / (x1 - x0)


def lagrange_interpolate(x: Sequence[float], y: Sequence[float], value: float) -> float:
    """Evaluate the unique Lagrange interpolating polynomial at ``value``."""
    xs, ys = _points(x, y)
    value = _number(value, "value")
    total = 0.0
    for i, yi in enumerate(ys):
        term = yi
        for j, xj in enumerate(xs):
            if i != j:
                term *= (value - xj) / (xs[i] - xj)
        total += term
    return total


def newton_coefficients(x: Sequence[float], y: Sequence[float]) -> tuple[float, ...]:
    """Return Newton divided-difference coefficients for the supplied points."""
    xs, ys = _points(x, y)
    coefficients = list(ys)
    for order in range(1, len(xs)):
        for index in range(len(xs) - 1, order - 1, -1):
            coefficients[index] = (coefficients[index] - coefficients[index - 1]) / (xs[index] - xs[index - order])
    return tuple(coefficients)


def newton_evaluate(x: Sequence[float], coefficients: Sequence[float], value: float) -> float:
    """Evaluate a Newton-form polynomial using nested multiplication."""
    if not isinstance(x, Sequence) or not isinstance(coefficients, Sequence) or len(x) != len(coefficients) or not x:
        raise ValueError("x and coefficients must be non-empty sequences of equal length")
    xs = tuple(_number(item, "x value") for item in x)
    if len(set(xs)) != len(xs):
        raise ValueError("x values must be distinct")
    cs = tuple(_number(item, "coefficient") for item in coefficients)
    value = _number(value, "value")
    result = cs[-1]
    for index in range(len(cs) - 2, -1, -1):
        result = cs[index] + (value - xs[index]) * result
    return result


def polynomial_interpolate(x: Sequence[float], y: Sequence[float], value: float) -> float:
    """Evaluate an interpolating polynomial using Newton divided differences."""
    xs, ys = _points(x, y)
    return newton_evaluate(xs, newton_coefficients(xs, ys), value)


@dataclass(frozen=True, slots=True)
class CubicSpline:
    """Natural cubic spline; construct with :meth:`fit` and call :meth:`evaluate`."""

    x: tuple[float, ...]
    a: tuple[float, ...]
    b: tuple[float, ...]
    c: tuple[float, ...]
    d: tuple[float, ...]

    @classmethod
    def fit(cls, x: Sequence[float], y: Sequence[float]) -> CubicSpline:
        """Fit a natural cubic spline through at least two distinct points."""
        xs, ys = _points(x, y)
        if len(xs) < 2:
            raise ValueError("cubic spline requires at least two points")
        pairs = sorted(zip(xs, ys))
        xs, ys = tuple(item[0] for item in pairs), tuple(item[1] for item in pairs)
        n = len(xs) - 1
        h = [xs[i + 1] - xs[i] for i in range(n)]
        alpha = [0.0] * (n + 1)
        for i in range(1, n):
            alpha[i] = 3.0 / h[i] * (ys[i + 1] - ys[i]) - 3.0 / h[i - 1] * (ys[i] - ys[i - 1])
        _lower, diagonal, upper, z = [1.0] + [0.0] * n, [0.0] * (n + 1), [0.0] * (n + 1), [0.0] * (n + 1)
        diagonal[0] = 1.0
        for i in range(1, n):
            diagonal[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * upper[i - 1]
            upper[i] = h[i] / diagonal[i]
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / diagonal[i]
        diagonal[n] = 1.0
        c = [0.0] * (n + 1)
        b, d = [0.0] * n, [0.0] * n
        for j in range(n - 1, -1, -1):
            c[j] = z[j] - upper[j] * c[j + 1]
            b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
        return cls(xs, ys[:-1], tuple(b), tuple(c[:-1]), tuple(d))

    def evaluate(self, value: float, *, extrapolation: Extrapolation = "raise") -> float:
        """Evaluate the spline with an explicit extrapolation policy."""
        value = _apply_policy(_number(value, "value"), self.x, extrapolation)
        index = max(0, min(len(self.a) - 1, bisect.bisect_right(self.x, value) - 1))
        delta = value - self.x[index]
        return self.a[index] + self.b[index] * delta + self.c[index] * delta**2 + self.d[index] * delta**3
