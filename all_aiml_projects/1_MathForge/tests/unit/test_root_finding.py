import math

import pytest

from mathforge.optimization.root_finding import (
    ConvergenceError,
    InvalidInputError,
    RootFindingError,
    RootResult,
    bisection,
    newton_raphson,
    secant,
)


class TestBisection:
    def test_finds_positive_root(self):
        result = bisection(lambda x: x * x - 4, 0, 3)
        assert isinstance(result, RootResult)
        assert result.root == pytest.approx(2.0, abs=1e-9)
        assert abs(result.function_value) < 1e-8
        assert result.converged
        assert result.method == "bisection"

    def test_finds_negative_root(self):
        result = bisection(lambda x: x * x - 4, -3, 0)
        assert result.root == pytest.approx(-2.0, abs=1e-9)

    def test_endpoint_is_root(self):
        result = bisection(lambda x: x - 2, 2, 5)
        assert result.root == 2
        assert result.iterations == 0

    def test_accepts_decreasing_function(self):
        result = bisection(lambda x: 3 - x, 0, 5)
        assert result.root == pytest.approx(3.0, abs=1e-9)

    def test_custom_tolerances(self):
        result = bisection(
            lambda x: x**3 - 2, 1, 2, x_tolerance=1e-8, f_tolerance=1e-8
        )
        assert result.root == pytest.approx(2 ** (1 / 3), abs=1e-7)

    def test_rejects_same_sign_endpoints(self):
        with pytest.raises(InvalidInputError):
            bisection(lambda x: x * x + 1, -1, 1)

    def test_rejects_reversed_interval(self):
        with pytest.raises(InvalidInputError):
            bisection(lambda x: x, 2, 1)

    def test_raises_when_iteration_budget_is_insufficient(self):
        with pytest.raises(ConvergenceError):
            bisection(lambda x: x * x - 2, 1, 2, max_iterations=1)


class TestNewtonRaphson:
    def test_finds_square_root_of_two(self):
        result = newton_raphson(
            lambda x: x * x - 2,
            lambda x: 2 * x,
            1.0,
        )
        assert result.root == pytest.approx(math.sqrt(2), abs=1e-9)
        assert abs(result.function_value) < 1e-9
        assert result.method == "newton_raphson"

    def test_finds_root_of_cubic(self):
        result = newton_raphson(
            lambda x: x**3 - 8,
            lambda x: 3 * x * x,
            1.5,
        )
        assert result.root == pytest.approx(2.0, abs=1e-9)

    def test_initial_guess_is_root(self):
        result = newton_raphson(lambda x: x - 5, lambda x: 1, 5)
        assert result.root == 5
        assert result.iterations == 0

    def test_rejects_zero_derivative(self):
        with pytest.raises(ConvergenceError):
            newton_raphson(lambda x: x * x + 1, lambda x: 0, 1)

    def test_raises_when_iteration_budget_is_insufficient(self):
        with pytest.raises(ConvergenceError):
            newton_raphson(
                lambda x: x * x - 2, lambda x: 2 * x, 1, max_iterations=1
            )


class TestSecant:
    def test_finds_square_root_of_two(self):
        result = secant(lambda x: x * x - 2, 1, 2)
        assert result.root == pytest.approx(math.sqrt(2), abs=1e-8)
        assert abs(result.function_value) < 1e-8
        assert result.method == "secant"

    def test_finds_root_of_cos_minus_x(self):
        result = secant(lambda x: math.cos(x) - x, 0, 1)
        assert result.root == pytest.approx(0.7390851332, abs=1e-8)

    def test_initial_guess_is_root(self):
        result = secant(lambda x: x - 3, 3, 5)
        assert result.root == 3
        assert result.iterations == 0

    def test_rejects_identical_guesses(self):
        with pytest.raises(InvalidInputError):
            secant(lambda x: x, 1, 1)

    def test_rejects_zero_denominator(self):
        with pytest.raises(ConvergenceError):
            secant(lambda x: 1.0, 0, 1)


class TestValidation:
    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
    def test_invalid_max_iterations(self, bad):
        with pytest.raises(InvalidInputError):
            bisection(lambda x: x, -1, 1, max_iterations=bad)

    @pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan, True, None])
    def test_invalid_tolerance(self, bad):
        with pytest.raises(InvalidInputError):
            bisection(lambda x: x, -1, 1, x_tolerance=bad)

    @pytest.mark.parametrize("bad", [math.inf, math.nan, True, None, "2"])
    def test_invalid_initial_guess(self, bad):
        with pytest.raises(InvalidInputError):
            newton_raphson(lambda x: x, lambda x: 1, bad)

    def test_non_callable_function(self):
        with pytest.raises(InvalidInputError):
            bisection(42, -1, 1)

    def test_non_numeric_function_output(self):
        with pytest.raises(ConvergenceError):
            bisection(lambda x: "not numeric", -1, 1)

    def test_non_finite_function_output(self):
        with pytest.raises(ConvergenceError):
            bisection(lambda x: math.nan, -1, 1)

    def test_exception_hierarchy(self):
        assert issubclass(InvalidInputError, RootFindingError)
        assert issubclass(ConvergenceError, RootFindingError)
