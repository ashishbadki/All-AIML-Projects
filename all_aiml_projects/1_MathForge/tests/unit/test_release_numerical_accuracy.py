"""Analytical and conditioning checks for release-level numerical behavior."""

from __future__ import annotations

import math

import pytest

from mathforge.differential_equations import runge_kutta4
from mathforge.interpolation import newton_coefficients, newton_evaluate
from mathforge.linalg import Matrix, Vector, condition_number, solve
from mathforge.signal_processing import fft, ifft


def test_runge_kutta4_matches_exponential_analytical_solution() -> None:
    """Ten RK4 steps for y'=y have a known, small fourth-order error."""
    solution = runge_kutta4(lambda time, value: value, 0.0, 1.0, 1.0, 0.1)
    assert solution.values[-1] == pytest.approx(math.e, abs=3e-6)


def test_solve_rejects_a_singular_system() -> None:
    """A singular coefficient matrix cannot have a unique solution."""
    with pytest.raises(ValueError):
        solve(Matrix([[1, 2], [2, 4]]), Vector([1, 2]))


def test_condition_number_identifies_an_ill_conditioned_matrix() -> None:
    """A nearly dependent two-by-two system has a large condition number."""
    matrix = Matrix([[1.0, 1.0], [1.0, 1.0 + 1e-8]])
    assert condition_number(matrix) > 1e7


def test_fft_inverse_round_trip_and_newton_nodes_are_stable() -> None:
    """Verify discrete-transform and interpolation invariants at fixed inputs."""
    signal = [1.0, -2.0, 3.0, -4.0]
    assert ifft(fft(signal)) == pytest.approx(signal, abs=1e-10)
    x_values = [0.0, 1.0, 2.0]
    coefficients = newton_coefficients(x_values, [1.0, 3.0, 5.0])
    assert [newton_evaluate(x_values, coefficients, value) for value in x_values] == pytest.approx([1.0, 3.0, 5.0])
