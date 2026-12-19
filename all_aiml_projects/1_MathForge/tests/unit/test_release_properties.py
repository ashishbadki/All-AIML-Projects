"""Property tests for release-critical mathematical identities."""
from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mathforge.interpolation import newton_coefficients, newton_evaluate
from mathforge.signal_processing import convolution, dft, fft, idft, ifft
from mathforge.statistics.probability import binomial_pmf

FINITE = st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False)
PROBABILITY = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


@given(st.lists(FINITE, min_size=4, max_size=4))
def test_fft_matches_dft_and_inverse_recovers_signal(values: list[float]) -> None:
    """Radix-2 FFT agrees with DFT and both inverse transforms round-trip."""
    expected = dft(values)
    assert fft(values) == pytest.approx(expected, abs=1e-10)
    assert ifft(fft(values)) == pytest.approx(values, abs=1e-10)
    assert idft(expected) == pytest.approx(values, abs=1e-10)


@given(st.lists(FINITE, min_size=1, max_size=6), st.lists(FINITE, min_size=1, max_size=6))
def test_convolution_is_commutative(first: list[float], second: list[float]) -> None:
    """Finite discrete convolution commutes."""
    assert convolution(first, second) == pytest.approx(convolution(second, first), abs=1e-10)


@given(PROBABILITY)
def test_binomial_pmf_normalizes(probability: float) -> None:
    """The finite binomial mass function sums to one, including endpoints."""
    assert math.fsum(binomial_pmf(index, 8, probability) for index in range(9)) == pytest.approx(1.0, abs=1e-12)


@given(st.lists(st.integers(-50, 50), min_size=3, max_size=3, unique=True), st.lists(FINITE, min_size=3, max_size=3))
def test_newton_interpolant_reproduces_data_points(x_values: list[int], y_values: list[float]) -> None:
    """Every Newton interpolant passes through each supplied distinct point."""
    coefficients = newton_coefficients(x_values, y_values)
    for x_value, y_value in zip(x_values, y_values):
        assert newton_evaluate(x_values, coefficients, x_value) == pytest.approx(y_value, abs=1e-9)
