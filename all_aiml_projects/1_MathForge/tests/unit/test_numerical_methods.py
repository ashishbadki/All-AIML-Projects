import math

import pytest

from mathforge.optimization.numerical_methods import (
    InvalidInputError,
    ODESolution,
    OptimizationResult,
    adam,
    backtracking_line_search,
    bfgs,
    conjugate_gradient,
    euler,
    gauss_seidel,
    gradient_descent,
    heun,
    jacobi,
    momentum,
    penalty_method,
    projected_gradient_descent,
    rmsprop,
    runge_kutta4,
    stochastic_gradient_descent,
)


def quadratic(point):
    return (point[0] - 3.0) ** 2 + 2.0 * (point[1] + 1.0) ** 2


def quadratic_gradient(point):
    return (2.0 * (point[0] - 3.0), 4.0 * (point[1] + 1.0))


class TestFirstOrderOptimizers:
    def test_gradient_descent(self):
        result = gradient_descent(
            quadratic, quadratic_gradient, (0.0, 0.0),
            learning_rate=0.1, tolerance=1e-7
        )
        assert isinstance(result, OptimizationResult)
        assert result.point == pytest.approx((3.0, -1.0), abs=1e-5)
        assert result.value < 1e-8
        assert result.converged

    def test_momentum(self):
        result = momentum(
            quadratic, quadratic_gradient, (0.0, 0.0),
            learning_rate=0.05, tolerance=1e-6
        )
        assert result.point == pytest.approx((3.0, -1.0), abs=1e-4)

    def test_rmsprop(self):
        result = rmsprop(
            quadratic, quadratic_gradient, (0.0, 0.0),
            learning_rate=0.05, tolerance=1e-5, max_iterations=5000
        )
        assert result.point == pytest.approx((3.0, -1.0), abs=2e-3)

    def test_adam(self):
        result = adam(
            quadratic, quadratic_gradient, (0.0, 0.0),
            learning_rate=0.05, tolerance=1e-6, max_iterations=5000
        )
        assert result.point == pytest.approx((3.0, -1.0), abs=2e-3)

    def test_sgd_with_samples(self):
        # Each sample contributes a gradient; the average objective is (x-2)^2.
        samples = (1.0, 3.0)
        result = stochastic_gradient_descent(
            lambda p: (p[0] - 2.0) ** 2,
            lambda p, sample: (2.0 * (p[0] - sample),),
            (0.0,),
            samples,
            learning_rate=0.1,
            tolerance=1e-2,
            epochs=1000,
        )
        assert result.point[0] == pytest.approx(2.0, abs=1e-2)

    def test_gradient_descent_rejects_bad_initial(self):
        with pytest.raises(InvalidInputError):
            gradient_descent(quadratic, quadratic_gradient, (1.0, float("nan")))

    def test_optimizer_rejects_non_callable(self):
        with pytest.raises(InvalidInputError):
            gradient_descent(5, quadratic_gradient, (0.0, 0.0))

    def test_optimizer_rejects_bad_learning_rate(self):
        with pytest.raises(InvalidInputError):
            adam(quadratic, quadratic_gradient, (0.0, 0.0), learning_rate=0)

    def test_momentum_rejects_invalid_coefficient(self):
        with pytest.raises(InvalidInputError):
            momentum(quadratic, quadratic_gradient, (0.0, 0.0), momentum_coefficient=1)


class TestIterativeLinearSolvers:
    MATRIX = ((4.0, 1.0), (1.0, 3.0))
    RHS = (1.0, 2.0)
    EXPECTED = (1.0 / 11.0, 7.0 / 11.0)

    def test_jacobi(self):
        result = jacobi(self.MATRIX, self.RHS)
        assert result.solution == pytest.approx(self.EXPECTED, abs=1e-8)
        assert result.residual_norm < 1e-9

    def test_gauss_seidel(self):
        result = gauss_seidel(self.MATRIX, self.RHS)
        assert result.solution == pytest.approx(self.EXPECTED, abs=1e-8)

    def test_conjugate_gradient(self):
        result = conjugate_gradient(self.MATRIX, self.RHS)
        assert result.solution == pytest.approx(self.EXPECTED, abs=1e-8)

    def test_iterative_solver_rejects_non_square_matrix(self):
        with pytest.raises(InvalidInputError):
            jacobi(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)), (1.0, 2.0))

    def test_iterative_solver_rejects_zero_diagonal(self):
        with pytest.raises(InvalidInputError):
            gauss_seidel(((0.0, 1.0), (1.0, 2.0)), (1.0, 2.0))

    def test_cg_rejects_non_symmetric_matrix(self):
        with pytest.raises(InvalidInputError):
            conjugate_gradient(((2.0, 1.0), (0.0, 2.0)), (1.0, 1.0))

    def test_cg_rejects_non_positive_definite_matrix(self):
        with pytest.raises(InvalidInputError):
            conjugate_gradient(((1.0, 2.0), (2.0, 1.0)), (1.0, 1.0))

    def test_solver_rejects_dimension_mismatch(self):
        with pytest.raises(InvalidInputError):
            jacobi(((1.0, 0.0), (0.0, 1.0)), (1.0,))


class TestODESolvers:
    @staticmethod
    def rhs(t, y):
        del t
        return y

    def test_euler_exponential_growth(self):
        result = euler(self.rhs, 0.0, 1.0, 1.0, 0.1)
        assert isinstance(result, ODESolution)
        assert result.values[-1] == pytest.approx(2.5937424601)

    def test_heun_more_accurate_than_euler(self):
        exact = math.e
        euler_result = euler(self.rhs, 0.0, 1.0, 1.0, 0.1)
        heun_result = heun(self.rhs, 0.0, 1.0, 1.0, 0.1)
        assert abs(float(heun_result.values[-1]) - exact) < abs(
            float(euler_result.values[-1]) - exact
        )

    def test_rk4_accuracy(self):
        result = runge_kutta4(self.rhs, 0.0, 1.0, 1.0, 0.1)
        assert result.values[-1] == pytest.approx(math.e, abs=3e-6)

    def test_rk4_vector_system(self):
        result = runge_kutta4(
            lambda t, y: (y[1], -y[0]),
            0.0, (0.0, 1.0), math.pi / 2.0, 0.01
        )
        assert result.values[-1][0] == pytest.approx(1.0, abs=1e-7)
        assert result.values[-1][1] == pytest.approx(0.0, abs=1e-7)

    def test_backward_integration(self):
        result = runge_kutta4(self.rhs, 1.0, math.e, 0.0, 0.1)
        assert result.times[-1] == pytest.approx(0.0)
        assert result.values[-1] == pytest.approx(1.0, abs=3e-6)

    def test_zero_interval(self):
        result = euler(self.rhs, 2.0, 4.0, 2.0, 0.1)
        assert result.times == (2.0,)
        assert result.values == (4.0,)

    def test_ode_rejects_nonpositive_step(self):
        with pytest.raises(InvalidInputError):
            euler(self.rhs, 0.0, 1.0, 1.0, 0.0)


class TestConstrainedOptimization:
    def test_projected_gradient_respects_box_bounds(self):
        result = projected_gradient_descent(
            lambda p: (p[0] - 3.0) ** 2,
            lambda p: (2.0 * (p[0] - 3.0),),
            (0.0,),
            ((None, 2.0),),
            learning_rate=0.1,
            tolerance=1e-8,
        )
        assert result.point[0] == pytest.approx(2.0, abs=1e-6)

    def test_projected_gradient_rejects_bad_bounds(self):
        with pytest.raises(InvalidInputError):
            projected_gradient_descent(
                lambda p: p[0] ** 2, lambda p: (2 * p[0],),
                (0.0,), ((2.0, 1.0),)
            )

    def test_penalty_method_inequality_constraint(self):
        result = penalty_method(
            lambda p: (p[0] - 3.0) ** 2,
            (lambda p: p[0] - 1.0,),
            (0.0,),
            penalty=10.0,
            outer_iterations=10,
            inner_iterations=5000,
            learning_rate=0.05,
            tolerance=1e-5,
        )
        assert result.point[0] <= 1.001
        assert result.point[0] == pytest.approx(1.0, abs=2e-3)

    def test_penalty_rejects_empty_constraints(self):
        with pytest.raises(InvalidInputError):
            penalty_method(lambda p: p[0] ** 2, (), (1.0,))


class TestAdvancedOptimization:
    def test_backtracking_line_search(self):
        step = backtracking_line_search(
            lambda p: (p[0] - 2.0) ** 2,
            (0.0,), (1.0,), (-4.0,)
        )
        assert 0.0 < step <= 1.0
        assert (step - 2.0) ** 2 < 4.0

    def test_line_search_rejects_ascent_direction(self):
        with pytest.raises(InvalidInputError):
            backtracking_line_search(
                lambda p: p[0] ** 2, (1.0,), (1.0,), (2.0,)
            )

    def test_bfgs_quadratic(self):
        result = bfgs(
            quadratic, quadratic_gradient, (0.0, 0.0), tolerance=1e-7
        )
        assert result.point == pytest.approx((3.0, -1.0), abs=1e-5)
        assert result.value < 1e-8

    def test_bfgs_rosenbrock(self):
        def objective(p):
            return 100.0 * (p[1] - p[0] ** 2) ** 2 + (1.0 - p[0]) ** 2

        def grad(p):
            x, y = p
            return (
                -400.0 * x * (y - x * x) - 2.0 * (1.0 - x),
                200.0 * (y - x * x),
            )

        result = bfgs(
            objective, grad, (-1.2, 1.0),
            tolerance=1e-6, max_iterations=2000
        )
        assert result.point == pytest.approx((1.0, 1.0), abs=2e-3)

    def test_bfgs_rejects_bad_initial_point(self):
        with pytest.raises(InvalidInputError):
            bfgs(quadratic, quadratic_gradient, (0.0, float("inf")))


class TestInputValidation:
    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
    def test_invalid_iteration_count(self, bad):
        with pytest.raises(InvalidInputError):
            jacobi(((2.0,),), (1.0,), max_iterations=bad)

    @pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan, True])
    def test_invalid_tolerance(self, bad):
        with pytest.raises(InvalidInputError):
            gradient_descent(
                lambda p: p[0] ** 2, lambda p: (2 * p[0],),
                (1.0,), tolerance=bad
            )
