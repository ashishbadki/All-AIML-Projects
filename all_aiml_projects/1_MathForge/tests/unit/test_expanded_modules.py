"""Regression tests for MathForge's completed scientific-computing modules."""
from __future__ import annotations

import math

import pytest

from mathforge.differential_equations.differential_equations import (
    adaptive_runge_kutta,
    midpoint,
    runge_kutta4,
)
from mathforge.geometry.geometry import (
    Point2D,
    Point3D,
    centroid,
    convex_hull,
    distance,
    line_intersection,
    point_in_polygon,
    polygon_area,
)
from mathforge.interpolation.interpolation import (
    CubicSpline,
    lagrange_interpolate,
    linear_interpolate,
    newton_coefficients,
    newton_evaluate,
)
from mathforge.linalg import (
    Matrix,
    cholesky_decomposition,
    symmetric_eigendecomposition,
)
from mathforge.numerical_analysis.numerical_analysis import (
    absolute_error,
    convergence_order,
    relative_error,
    richardson_extrapolation,
)
from mathforge.signal_processing.signal_processing import (
    convolution,
    dft,
    fft,
    high_pass_filter,
    idft,
    ifft,
    moving_average,
)
from mathforge.statistics.distributions import (
    RandomGenerator,
    beta_cdf,
    beta_pdf,
    exponential_ppf,
    gamma_cdf,
    gamma_pdf,
    multinomial_pmf,
    normal_ppf,
    poisson_cdf,
)
from mathforge.statistics.inference import (
    chi_square_test,
    independent_t_test,
    one_sample_t_test,
    permutation_test,
)


def test_numerical_analysis_error_and_extrapolation_utilities() -> None:
    assert absolute_error(1.1, 1.0) == pytest.approx(0.1)
    assert relative_error(1.1, 1.0) == pytest.approx(0.1)
    assert richardson_extrapolation(1.1, 1.025, 2) == pytest.approx(1.0)
    assert convergence_order((0.1, 0.025, 0.00625)) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        relative_error(1.0, 0.0)


def test_interpolation_and_spline_validation() -> None:
    assert linear_interpolate([0, 2], [0, 4], 1) == pytest.approx(2)
    assert lagrange_interpolate([0, 1, 2], [0, 1, 4], 3) == pytest.approx(9)
    xs = (0.0, 1.0, 2.0)
    assert newton_evaluate(xs, newton_coefficients(xs, (0, 1, 4)), 3) == pytest.approx(9)
    spline = CubicSpline.fit([0, 1, 2], [0, 1, 0])
    assert spline.evaluate(1) == pytest.approx(1)
    with pytest.raises(ValueError):
        linear_interpolate([0, 0], [1, 2], 0)


def test_fourier_transforms_convolution_and_filters() -> None:
    signal = (1, 2, 3, 4)
    assert ifft(fft(signal)) == pytest.approx(signal)
    assert idft(dft(signal)) == pytest.approx(signal)
    assert convolution([1, 2], [3, 4]) == pytest.approx((3, 10, 8))
    assert moving_average([1, 2, 3], 2) == pytest.approx((1.5, 2.5))
    assert high_pass_filter([1, 3, 5], 2)[0] == pytest.approx(0)
    with pytest.raises(ValueError):
        fft([1, 2, 3])


def test_ode_scalar_system_and_adaptive_accuracy() -> None:
    solution = runge_kutta4(lambda _time, value: value, 0, 1, 1, 0.1)
    assert solution.values[-1] == pytest.approx(math.e, abs=3e-6)
    system = midpoint(lambda _time, value: (value[1], -value[0]), 0, (0, 1), math.pi / 2, 0.001)
    assert system.values[-1][0] == pytest.approx(1.0, abs=2e-6)  # type: ignore[index]
    adaptive = adaptive_runge_kutta(lambda _time, value: value, 0, 1, 1, tolerance=1e-8)
    assert adaptive.values[-1] == pytest.approx(math.e, abs=1e-7)


def test_geometry_handles_hull_area_intersection_and_centroid() -> None:
    points = [Point2D(0, 0), Point2D(1, 0), Point2D(1, 1), Point2D(0, 1), Point2D(.5, .5)]
    assert polygon_area(points[:4]) == pytest.approx(1)
    assert len(convex_hull(points)) == 4
    assert point_in_polygon(Point2D(.5, .5), points[:4])
    assert line_intersection(Point2D(0, 0), Point2D(1, 1), Point2D(0, 1), Point2D(1, 0)) == Point2D(.5, .5)
    assert distance(Point3D(0, 0, 0), Point3D(1, 2, 2)) == pytest.approx(3)
    assert centroid([Point2D(0, 0), Point2D(2, 2)]) == Point2D(1, 1)


def test_distributions_sampling_and_inference() -> None:
    assert beta_pdf(.5, 2, 2) == pytest.approx(1.5)
    assert beta_cdf(.5, 2, 2) == pytest.approx(.5)
    assert gamma_pdf(1, 1) == pytest.approx(math.exp(-1))
    assert gamma_cdf(1, 1) == pytest.approx(1 - math.exp(-1))
    assert poisson_cdf(2, 1) == pytest.approx(5 * math.exp(-1) / 2)
    assert exponential_ppf(.5) == pytest.approx(math.log(2))
    assert normal_ppf(.5) == pytest.approx(0)
    assert multinomial_pmf([1, 1], [.5, .5]) == pytest.approx(.5)
    assert RandomGenerator(3).normal() == RandomGenerator(3).normal()
    assert one_sample_t_test([1, 2, 3, 4, 5], 0).p_value < .05
    assert independent_t_test([1, 2, 3], [10, 11, 12]).p_value < .05
    assert chi_square_test([10, 20], [15, 15]).p_value < .2
    assert 0 <= permutation_test([1, 2, 3], [8, 9, 10], 100, seed=1) <= 1


def test_cholesky_and_symmetric_eigendecomposition() -> None:
    matrix = Matrix([[4, 2], [2, 3]])
    lower = cholesky_decomposition(matrix)
    assert (lower @ lower.T).is_close(matrix, abs_tol=1e-12)
    values, vectors = symmetric_eigendecomposition(matrix)
    assert values == pytest.approx((5.5615528128, 1.4384471872))
    diagonal = Matrix([[values[0], 0], [0, values[1]]])
    assert (matrix @ vectors).is_close(vectors @ diagonal, abs_tol=1e-10)
