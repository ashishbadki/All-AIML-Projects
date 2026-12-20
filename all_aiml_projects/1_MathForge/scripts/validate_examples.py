"""Verify a curated, safe set of executable documentation examples.

This script deliberately invokes named public APIs instead of extracting and
executing arbitrary Markdown code fences. Add an assertion here when adding a
new executable example to the documentation.
"""

from __future__ import annotations

import math

from mathforge.calculus.calculus import integrate
from mathforge.differential_equations import runge_kutta4
from mathforge.geometry import Point2D, distance
from mathforge.information_theory import entropy
from mathforge.information_theory.compression import rle_compress, rle_decompress
from mathforge.interpolation import CubicSpline, linear_interpolate
from mathforge.linalg import Matrix, Vector, least_squares, solve
from mathforge.numerical_analysis import richardson_extrapolation
from mathforge.optimization import bisection
from mathforge.signal_processing import fft
from mathforge.statistics import mean


def main() -> None:
    """Run assertions corresponding to documented, supported public APIs."""
    vector = Vector([3, 4])
    assert vector.magnitude() == 5.0
    assert vector.normalize().values == (0.6, 0.8)

    matrix = Matrix([[3, 1], [1, 2]])
    assert solve(matrix, Vector([9, 8])).values == (2.0, 3.0)
    assert least_squares(
        Matrix([[1, 0], [1, 1], [1, 2]]), Vector([1, 3, 5])
    ).values == (1.0, 2.0)

    assert math.isclose(integrate(lambda value: value**2, 0.0, 1.0), 1 / 3)
    assert richardson_extrapolation(0.75, 0.6875, order=2) == 2 / 3
    assert math.isclose(bisection(lambda value: value**2 - 2, 1.0, 2.0).root, math.sqrt(2))

    assert linear_interpolate([0, 2], [0, 4], 1) == 2.0
    assert CubicSpline.fit([0, 1, 2], [0, 1, 0]).evaluate(1.0) == 1.0
    assert mean([1.0, 2.0, 3.0]) == 2.0

    compressed = rle_compress(b"aaab")
    assert rle_decompress(compressed) == b"aaab"
    assert entropy([0.5, 0.5]) == 1.0

    assert distance(Point2D(0, 0), Point2D(3, 4)) == 5.0
    assert fft([1, 2, 3, 4])[0] == 10 + 0j
    assert math.isclose(runge_kutta4(lambda time, value: value, 0, 1, 1, 0.1).values[-1], math.e, abs_tol=3e-6)

    print("Validated 12 curated public API documentation examples.")


if __name__ == "__main__":
    main()
