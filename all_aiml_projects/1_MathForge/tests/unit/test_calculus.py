
"""Tests for MathForge numerical calculus."""

import math

import pytest

from mathforge.calculus.calculus import (
    CalculusError,
    InvalidInputError,
    LimitDoesNotExistError,
    LimitError,
    detect_discontinuity,
    is_continuous,
    left_limit,
    limit,
    right_limit,
)

# ===========================================================================
# Basic numerical limits
# ===========================================================================


class TestNumericalLimits:
    """Tests for numerical limit calculations."""

    def test_limit_of_linear_function(self):
        result = limit(lambda x: 2 * x + 3, 2)
        assert result == pytest.approx(7.0, abs=1e-5)

    def test_limit_of_quadratic_function(self):
        result = limit(lambda x: x**2, 3)
        assert result == pytest.approx(9.0, abs=1e-5)

    def test_limit_of_polynomial(self):
        result = limit(lambda x: x**3 + 2 * x**2 - x, 2)
        assert result == pytest.approx(14.0, abs=1e-5)

    def test_limit_of_constant_function(self):
        result = limit(lambda x: 5.0, 10)
        assert result == pytest.approx(5.0)

    def test_limit_of_sine_function(self):
        result = limit(math.sin, 0)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_limit_of_cosine_function(self):
        result = limit(math.cos, 0)
        assert result == pytest.approx(1.0, abs=1e-5)

    def test_limit_of_exponential_function(self):
        result = limit(math.exp, 0)
        assert result == pytest.approx(1.0, abs=1e-5)

    def test_limit_at_negative_point(self):
        result = limit(lambda x: x**2, -3)
        assert result == pytest.approx(9.0, abs=1e-5)

    def test_limit_at_zero(self):
        result = limit(lambda x: x + 5, 0)
        assert result == pytest.approx(5.0, abs=1e-5)


# ===========================================================================
# Left-hand limits
# ===========================================================================


class TestLeftLimits:
    """Tests for left-hand limit calculations."""

    def test_left_limit_linear_function(self):
        result = left_limit(lambda x: 2 * x, 3)
        assert result == pytest.approx(6.0, abs=1e-5)

    def test_left_limit_quadratic_function(self):
        result = left_limit(lambda x: x**2, 2)
        assert result == pytest.approx(4.0, abs=1e-5)

    def test_left_limit_at_zero(self):
        result = left_limit(lambda x: x**2, 0)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_left_limit_of_constant(self):
        result = left_limit(lambda x: 8.0, 5)
        assert result == pytest.approx(8.0)

    def test_left_limit_piecewise_function(self):
        def function(x):
            return 0.0 if x < 0 else 1.0

        result = left_limit(function, 0)
        assert result == pytest.approx(0.0)


# ===========================================================================
# Right-hand limits
# ===========================================================================


class TestRightLimits:
    """Tests for right-hand limit calculations."""

    def test_right_limit_linear_function(self):
        result = right_limit(lambda x: 3 * x, 2)
        assert result == pytest.approx(6.0, abs=1e-5)

    def test_right_limit_quadratic_function(self):
        result = right_limit(lambda x: x**2, 3)
        assert result == pytest.approx(9.0, abs=1e-5)

    def test_right_limit_at_zero(self):
        result = right_limit(lambda x: x**2, 0)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_right_limit_piecewise_function(self):
        def function(x):
            return 0.0 if x < 0 else 1.0

        result = right_limit(function, 0)
        assert result == pytest.approx(1.0)


# ===========================================================================
# Removable discontinuities and undefined function values
# ===========================================================================


class TestRemovableLimits:
    """Tests for removable discontinuities."""

    def test_removable_discontinuity(self):
        def function(x):
            if x == 2:
                return 10.0

            return (x**2 - 4) / (x - 2)

        result = limit(function, 2)

        assert result == pytest.approx(4.0, abs=1e-5)

    def test_zero_over_zero_removable_limit(self):
        def function(x):
            if x == 0:
                return 100.0

            return math.sin(x) / x

        result = limit(function, 0)

        assert result == pytest.approx(1.0, abs=1e-5)

    def test_function_undefined_at_target(self):
        def function(x):
            if x == 1:
                raise ValueError("Undefined at x=1")

            return x + 2

        result = limit(function, 1)

        assert result == pytest.approx(3.0, abs=1e-5)


# ===========================================================================
# Limit direction
# ===========================================================================


class TestLimitDirection:
    """Tests for direction selection."""

    def test_left_direction(self):
        result = limit(
            lambda x: x,
            2,
            direction="left",
        )

        assert result == pytest.approx(2.0, abs=1e-5)

    def test_right_direction(self):
        result = limit(
            lambda x: x,
            2,
            direction="right",
        )

        assert result == pytest.approx(2.0, abs=1e-5)

    def test_both_directions(self):
        result = limit(
            lambda x: x**2,
            3,
            direction="both",
        )

        assert result == pytest.approx(9.0, abs=1e-5)

    def test_invalid_direction(self):
        with pytest.raises(InvalidInputError):
            limit(
                lambda x: x,
                2,
                direction="up",
            )


# ===========================================================================
# Limits that do not exist
# ===========================================================================


class TestNonexistentLimits:
    """Tests for divergent or nonexistent limits."""

    def test_jump_discontinuity(self):
        def function(x):
            return 0.0 if x < 0 else 1.0

        with pytest.raises(LimitDoesNotExistError):
            limit(function, 0)

    def test_infinite_discontinuity(self):
        with pytest.raises(LimitDoesNotExistError):
            limit(lambda x: 1 / x, 0)

    def test_oscillating_function(self):
        def function(x):
            return math.sin(1 / x)

        with pytest.raises(LimitDoesNotExistError):
            limit(function, 0)

    def test_domain_restriction(self):
        with pytest.raises(LimitDoesNotExistError):
            limit(math.sqrt, 0)


# ===========================================================================
# Continuity
# ===========================================================================


class TestContinuity:
    """Tests for numerical continuity."""

    def test_linear_function_is_continuous(self):
        assert is_continuous(lambda x: 2 * x + 1, 3)

    def test_polynomial_is_continuous(self):
        assert is_continuous(lambda x: x**3 + 2 * x, 2)

    def test_sine_is_continuous(self):
        assert is_continuous(math.sin, 0)

    def test_exponential_is_continuous(self):
        assert is_continuous(math.exp, 1)

    def test_removable_discontinuity_is_not_continuous(self):
        def function(x):
            if x == 2:
                return 10.0

            return (x**2 - 4) / (x - 2)

        assert not is_continuous(function, 2)

    def test_jump_discontinuity_is_not_continuous(self):
        def function(x):
            return 0.0 if x < 0 else 1.0

        assert not is_continuous(function, 0)

    def test_function_undefined_at_point(self):
        def function(x):
            if x == 1:
                raise ValueError("Undefined")

            return x**2

        assert not is_continuous(function, 1)


# ===========================================================================
# Discontinuity classification
# ===========================================================================


class TestDiscontinuityDetection:
    """Tests for discontinuity classification."""

    def test_continuous_function(self):
        result = detect_discontinuity(lambda x: x**2, 2)

        assert result == "continuous"

    def test_removable_discontinuity(self):
        def function(x):
            if x == 2:
                return 10.0

            return (x**2 - 4) / (x - 2)

        result = detect_discontinuity(function, 2)

        assert result == "removable"

    def test_removable_with_undefined_point(self):
        def function(x):
            if x == 0:
                raise ValueError("Undefined")

            return x**2

        result = detect_discontinuity(function, 0)

        assert result == "removable"

    def test_jump_discontinuity(self):
        def function(x):
            return 0.0 if x < 0 else 1.0

        result = detect_discontinuity(function, 0)

        assert result == "jump"

    def test_infinite_discontinuity(self):
        result = detect_discontinuity(
            lambda x: 1 / x,
            0,
        )

        assert result == "infinite_or_unbounded"

    def test_oscillatory_discontinuity(self):
        result = detect_discontinuity(
            lambda x: math.sin(1 / x),
            0,
        )

        assert result == "oscillatory_or_unresolved"


# ===========================================================================
# Input validation
# ===========================================================================


class TestInputValidation:
    """Tests for invalid arguments."""

    def test_non_callable_function(self):
        with pytest.raises(InvalidInputError):
            limit(123, 2)

    @pytest.mark.parametrize(
        "point",
        [math.inf, -math.inf, math.nan, "2", None, True],
    )
    def test_invalid_point(self, point):
        with pytest.raises(InvalidInputError):
            limit(lambda x: x, point)

    @pytest.mark.parametrize(
        "step",
        [0, -1, math.inf, math.nan, True],
    )
    def test_invalid_initial_step(self, step):
        with pytest.raises(InvalidInputError):
            limit(
                lambda x: x,
                2,
                initial_step=step,
            )

    @pytest.mark.parametrize(
        "tolerance",
        [0, -1, math.inf, math.nan, True],
    )
    def test_invalid_tolerance(self, tolerance):
        with pytest.raises(InvalidInputError):
            limit(
                lambda x: x,
                2,
                tolerance=tolerance,
            )

    @pytest.mark.parametrize(
        "iterations",
        [0, -1, 1, 2, 3, 4.5, True],
    )
    def test_invalid_max_iterations(self, iterations):
        with pytest.raises(InvalidInputError):
            limit(
                lambda x: x,
                2,
                max_iterations=iterations,
            )

    def test_non_numeric_function_output(self):
        with pytest.raises(LimitError):
            limit(lambda x: "invalid", 2)

    def test_non_finite_function_output(self):
        with pytest.raises(LimitError):
            limit(lambda x: math.inf, 2)

    def test_boolean_function_output(self):
        with pytest.raises(LimitError):
            limit(lambda x: True, 2)


# ===========================================================================
# Numerical edge cases
# ===========================================================================


class TestNumericalEdgeCases:
    """Tests for numerical behavior and custom parameters."""

    def test_custom_initial_step(self):
        result = limit(
            lambda x: x**2,
            2,
            initial_step=0.5,
        )

        assert result == pytest.approx(4.0, abs=1e-5)

    def test_custom_tolerance(self):
        result = limit(
            lambda x: x**2,
            2,
            tolerance=1e-8,
        )

        assert result == pytest.approx(4.0, abs=1e-6)

    def test_custom_iteration_limit(self):
        result = limit(
            lambda x: 5.0,
            2,
            max_iterations=4,
        )

        assert result == pytest.approx(5.0)

    def test_invalid_function_during_evaluation(self):
        def function(x):
            raise ZeroDivisionError("Division by zero")

        with pytest.raises(LimitError):
            limit(function, 2)

    def test_limit_of_small_values(self):
        result = limit(
            lambda x: 1e-9 * x,
            0,
        )

        assert result == pytest.approx(0.0, abs=1e-10)

    def test_discontinuity_analysis_at_negative_point(self):
        result = detect_discontinuity(
            lambda x: x**2,
            -2,
        )

        assert result == "continuous"


# ===========================================================================
# Exception hierarchy
# ===========================================================================


class TestExceptionHierarchy:
    """Tests for public exception inheritance."""

    def test_invalid_input_inherits_calculus_error(self):
        assert issubclass(InvalidInputError, CalculusError)

    def test_limit_error_inherits_calculus_error(self):
        assert issubclass(LimitError, CalculusError)

    def test_nonexistent_limit_inherits_limit_error(self):
        assert issubclass(
            LimitDoesNotExistError,
            LimitError,
        )
