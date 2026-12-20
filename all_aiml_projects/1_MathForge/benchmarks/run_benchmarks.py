"""Run small, reproducible MathForge microbenchmarks outside the test suite."""

from __future__ import annotations

import argparse
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable

from mathforge.calculus.calculus import derivative
from mathforge.differential_equations import runge_kutta4
from mathforge.geometry import Point2D, convex_hull
from mathforge.information_theory import entropy
from mathforge.interpolation import CubicSpline
from mathforge.linalg import Matrix
from mathforge.numerical_analysis import richardson_extrapolation
from mathforge.optimization import bisection
from mathforge.signal_processing import fft
from mathforge.statistics import mean


def median_seconds(operation: Callable[[], object], warmups: int, repeats: int) -> float:
    """Return median elapsed seconds after unmeasured warm-up calls."""
    for _ in range(warmups):
        operation()
    measurements: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        measurements.append(time.perf_counter() - started)
    return statistics.median(measurements)


def operations() -> dict[str, Callable[[], object]]:
    """Create deterministic benchmark cases spanning implemented domains."""
    matrix = Matrix([[float(row * 12 + column) for column in range(12)] for row in range(12)])
    spline = CubicSpline.fit([0, 1, 2, 3], [0, 1, 0, 1])
    points = [Point2D(float(index % 8), float(index // 8)) for index in range(64)]
    return {
        "linear_algebra.matrix_multiply_12x12": lambda: matrix @ matrix,
        "calculus.central_derivative": lambda: derivative(math.sin, 0.5),
        "numerical_analysis.richardson": lambda: richardson_extrapolation(0.75, 0.6875, 2),
        "optimization.bisection": lambda: bisection(lambda value: value * value - 2, 1.0, 2.0),
        "interpolation.cubic_spline_evaluate": lambda: spline.evaluate(1.5),
        "statistics.mean_256": lambda: mean(range(256)),
        "information_theory.entropy_4": lambda: entropy([0.1, 0.2, 0.3, 0.4]),
        "geometry.convex_hull_64": lambda: convex_hull(points),
        "differential_equations.rk4": lambda: runge_kutta4(lambda time, value: value, 0, 1, 1, 0.1),
        "signal_processing.fft_32": lambda: fft(range(32)),
    }


def main() -> None:
    """Run selected repetitions and print a table with median timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    arguments = parser.parse_args()
    if arguments.warmups < 0 or arguments.repeats < 1:
        raise SystemExit("warmups must be non-negative and repeats must be positive")
    print(f"Python {sys.version.split()[0]} | {platform.platform()}")
    print(f"Warm-ups: {arguments.warmups}; repetitions: {arguments.repeats}; statistic: median")
    for name, operation in operations().items():
        elapsed = median_seconds(operation, arguments.warmups, arguments.repeats)
        print(f"{name}: {elapsed * 1_000_000:.1f} us")


if __name__ == "__main__":
    main()
