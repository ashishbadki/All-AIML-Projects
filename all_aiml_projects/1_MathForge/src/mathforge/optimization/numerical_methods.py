"""Optimization algorithms and numerical methods implemented in pure Python.

The module contains optimization routines, iterative linear-system solvers,
initial-value ODE solvers, constrained optimization, and quasi-Newton methods.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]
Objective = Callable[[Vector], float]
GradientFunction = Callable[[Vector], Sequence[float]]
SampleGradientFunction = Callable[[Vector, object], Sequence[float]]
Constraint = Callable[[Vector], float]
ScalarOrVector = float | Vector
ODEFunction = Callable[[float, ScalarOrVector], ScalarOrVector]


class OptimizationError(Exception):
    """Base exception for optimization and numerical-method failures."""


class InvalidInputError(OptimizationError, ValueError):
    """Raised when an input has an invalid type, shape, or value."""


class ConvergenceError(OptimizationError):
    """Raised when an iterative algorithm does not converge."""


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Result of an optimization algorithm."""

    point: Vector
    value: float
    iterations: int
    converged: bool
    method: str
    gradient_norm: float
    history: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class LinearSystemResult:
    """Result of an iterative linear-system solver."""

    solution: Vector
    iterations: int
    residual_norm: float
    converged: bool
    method: str


@dataclass(frozen=True, slots=True)
class ODESolution:
    """Numerical solution of an initial-value ODE problem."""

    times: tuple[float, ...]
    values: tuple[ScalarOrVector, ...]
    method: str


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise InvalidInputError(f"{name} must be finite.")
    return result


def _positive(value: object, name: str) -> float:
    result = _real(value, name)
    if result <= 0.0:
        raise InvalidInputError(f"{name} must be greater than zero.")
    return result


def _nonnegative(value: object, name: str) -> float:
    result = _real(value, name)
    if result < 0.0:
        raise InvalidInputError(f"{name} must be nonnegative.")
    return result


def _iterations(value: object, name: str = "max_iterations") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidInputError(f"{name} must be a positive integer.")
    return value


def _vector(values: object, name: str = "vector") -> Vector:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise InvalidInputError(f"{name} must be a non-empty sequence of real numbers.")
    result = tuple(_real(value, f"{name} element") for value in values)
    if not result:
        raise InvalidInputError(f"{name} must not be empty.")
    return result


def _same_length(a: Vector, b: Vector, name: str = "vectors") -> None:
    if len(a) != len(b):
        raise InvalidInputError(f"{name} must have the same dimensions.")


def _dot(a: Vector, b: Vector) -> float:
    _same_length(a, b)
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(a: Vector) -> float:
    return math.sqrt(math.fsum(x * x for x in a))


def _add(a: Vector, b: Vector) -> Vector:
    _same_length(a, b)
    return tuple(x + y for x, y in zip(a, b))


def _subtract(a: Vector, b: Vector) -> Vector:
    _same_length(a, b)
    return tuple(x - y for x, y in zip(a, b))


def _scale(a: Vector, scalar: float) -> Vector:
    return tuple(scalar * x for x in a)


def _evaluate_objective(function: Objective, point: Vector) -> float:
    if not callable(function):
        raise InvalidInputError("objective must be callable.")
    try:
        value = function(point)
    except (ArithmeticError, ValueError, OverflowError) as exc:
        raise ConvergenceError("Objective evaluation failed.") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConvergenceError("Objective must return a real numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise ConvergenceError("Objective returned a non-finite value.")
    return result


def _evaluate_gradient(function: GradientFunction, point: Vector) -> Vector:
    if not callable(function):
        raise InvalidInputError("gradient must be callable.")
    try:
        result = _vector(function(point), "gradient")
    except OptimizationError:
        raise
    except (ArithmeticError, ValueError, OverflowError) as exc:
        raise ConvergenceError("Gradient evaluation failed.") from exc
    _same_length(point, result, "point and gradient")
    return result


def _validate_optimizer_inputs(
    initial: object,
    learning_rate: object,
    tolerance: object,
    max_iterations: object,
) -> tuple[Vector, float, float, int]:
    point = _vector(initial, "initial")
    rate = _positive(learning_rate, "learning_rate")
    tol = _positive(tolerance, "tolerance")
    count = _iterations(max_iterations)
    return point, rate, tol, count


def _run_first_order(
    objective: Objective,
    gradient: GradientFunction,
    initial: object,
    learning_rate: object,
    tolerance: object,
    max_iterations: object,
    method: str,
    update: Callable[[Vector, Vector, int], tuple[Vector, object]],
    state: object,
) -> OptimizationResult:
    point, rate, tol, count = _validate_optimizer_inputs(
        initial, learning_rate, tolerance, max_iterations
    )
    value = _evaluate_objective(objective, point)
    history = [value]
    grad_norm = math.inf

    for iteration in range(1, count + 1):
        grad = _evaluate_gradient(gradient, point)
        grad_norm = _norm(grad)
        if grad_norm <= tol:
            return OptimizationResult(
                point, value, iteration - 1, True, method, grad_norm, tuple(history)
            )

        next_point, _ = update(grad, point, iteration)
        next_value = _evaluate_objective(objective, next_point)
        if next_value > value and method == "gradient_descent":
            # A conservative backtracking safeguard prevents obvious divergence.
            trial_rate = rate
            accepted = False
            for _ in range(30):
                trial_rate *= 0.5
                candidate = _subtract(point, _scale(grad, trial_rate))
                candidate_value = _evaluate_objective(objective, candidate)
                if candidate_value <= value:
                    next_point, next_value, accepted = candidate, candidate_value, True
                    break
            if not accepted:
                raise ConvergenceError(f"{method} could not find a decreasing step.")
        point, value = next_point, next_value
        history.append(value)
        if _norm(_evaluate_gradient(gradient, point)) <= tol:
            final_grad = _evaluate_gradient(gradient, point)
            return OptimizationResult(
                point, value, iteration, True, method, _norm(final_grad), tuple(history)
            )

    final_grad = _evaluate_gradient(gradient, point)
    if _norm(final_grad) <= tol * 10.0:
        return OptimizationResult(
            point, value, count, True, method, _norm(final_grad), tuple(history)
        )
    raise ConvergenceError(f"{method} did not converge within {count} iterations.")


def gradient_descent(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    *,
    learning_rate: float = 0.01,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize an objective using batch gradient descent."""
    rate = _positive(learning_rate, "learning_rate")
    return _run_first_order(
        objective, gradient, initial, rate, tolerance, max_iterations,
        "gradient_descent",
        lambda grad, point, iteration: (_subtract(point, _scale(grad, rate)), None),
        None,
    )


def stochastic_gradient_descent(
    objective: Objective,
    sample_gradient: SampleGradientFunction,
    initial: Sequence[float],
    samples: Sequence[object],
    *,
    learning_rate: float = 0.01,
    tolerance: float = 1e-6,
    epochs: int = 1_000,
) -> OptimizationResult:
    """Minimize using per-sample gradients, cycling through samples each epoch."""
    point = _vector(initial, "initial")
    rate = _positive(learning_rate, "learning_rate")
    tol = _positive(tolerance, "tolerance")
    epoch_count = _iterations(epochs, "epochs")
    if not callable(objective) or not callable(sample_gradient):
        raise InvalidInputError("objective and sample_gradient must be callable.")
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence) or not samples:
        raise InvalidInputError("samples must be a non-empty sequence.")

    value = _evaluate_objective(objective, point)
    history = [value]
    for epoch in range(1, epoch_count + 1):
        effective_rate = rate / math.sqrt(epoch)
        for sample in samples:
            try:
                grad = _vector(sample_gradient(point, sample), "sample gradient")
            except OptimizationError:
                raise
            except (ArithmeticError, ValueError, OverflowError) as exc:
                raise ConvergenceError("Sample gradient evaluation failed.") from exc
            _same_length(point, grad, "point and sample gradient")
            point = _subtract(point, _scale(grad, effective_rate))
        value = _evaluate_objective(objective, point)
        history.append(value)
        sample_gradients = tuple(
            _vector(sample_gradient(point, sample), "sample gradient")
            for sample in samples
        )
        mean_gradient = tuple(
            math.fsum(grad[index] for grad in sample_gradients) / len(sample_gradients)
            for index in range(len(point))
        )
        gradient_norm = _norm(mean_gradient)
        if gradient_norm <= tol:
            return OptimizationResult(
                point, value, epoch, True, "stochastic_gradient_descent",
                gradient_norm, tuple(history)
            )
    raise ConvergenceError(f"SGD did not converge within {epoch_count} epochs.")


def momentum(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    *,
    learning_rate: float = 0.01,
    momentum_coefficient: float = 0.9,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize using classical momentum."""
    beta = _real(momentum_coefficient, "momentum_coefficient")
    if not 0.0 <= beta < 1.0:
        raise InvalidInputError("momentum_coefficient must be in [0, 1).")
    rate = _positive(learning_rate, "learning_rate")

    initial_point = _vector(initial, "initial")
    velocity_box = [(0.0,) * len(initial_point)]

    def safe_update(grad: Vector, point: Vector, iteration: int) -> tuple[Vector, object]:
        del iteration
        velocity = _add(_scale(velocity_box[0], beta), _scale(grad, rate))
        velocity_box[0] = velocity
        return _subtract(point, velocity), velocity

    return _run_first_order(
        objective, gradient, initial, rate, tolerance, max_iterations,
        "momentum", safe_update, None
    )


def rmsprop(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    *,
    learning_rate: float = 0.01,
    decay_rate: float = 0.9,
    epsilon: float = 1e-8,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize using RMSProp's exponentially weighted squared gradients."""
    decay = _real(decay_rate, "decay_rate")
    if not 0.0 <= decay < 1.0:
        raise InvalidInputError("decay_rate must be in [0, 1).")
    eps = _positive(epsilon, "epsilon")
    rate = _positive(learning_rate, "learning_rate")
    square_avg: list[Vector] = []

    def update(grad: Vector, point: Vector, iteration: int) -> tuple[Vector, object]:
        previous = square_avg[0] if square_avg else (0.0,) * len(grad)
        current = tuple(
            decay * old + (1.0 - decay) * g * g
            for old, g in zip(previous, grad)
        )
        square_avg[:] = [current]
        effective_rate = rate / (1.0 + 0.01 * iteration)
        step = tuple(effective_rate * g / (math.sqrt(v) + eps) for g, v in zip(grad, current))
        return _subtract(point, step), current

    return _run_first_order(
        objective, gradient, initial, rate, tolerance, max_iterations,
        "rmsprop", update, None
    )


def adam(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    *,
    learning_rate: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize using Adam with bias-corrected first and second moments."""
    b1 = _real(beta1, "beta1")
    b2 = _real(beta2, "beta2")
    if not 0.0 <= b1 < 1.0 or not 0.0 <= b2 < 1.0:
        raise InvalidInputError("beta1 and beta2 must be in [0, 1).")
    eps = _positive(epsilon, "epsilon")
    rate = _positive(learning_rate, "learning_rate")
    first: list[Vector] = []
    second: list[Vector] = []

    def update(grad: Vector, point: Vector, iteration: int) -> tuple[Vector, object]:
        old_m = first[0] if first else (0.0,) * len(grad)
        old_v = second[0] if second else (0.0,) * len(grad)
        m = tuple(b1 * old + (1.0 - b1) * g for old, g in zip(old_m, grad))
        v = tuple(b2 * old + (1.0 - b2) * g * g for old, g in zip(old_v, grad))
        first[:] = [m]
        second[:] = [v]
        m_hat = tuple(item / (1.0 - b1**iteration) for item in m)
        v_hat = tuple(item / (1.0 - b2**iteration) for item in v)
        effective_rate = rate / (1.0 + 0.01 * iteration)
        step = tuple(effective_rate * m_i / (math.sqrt(v_i) + eps) for m_i, v_i in zip(m_hat, v_hat))
        return _subtract(point, step), (m, v)

    return _run_first_order(
        objective, gradient, initial, rate, tolerance, max_iterations,
        "adam", update, None
    )


def _matrix(values: object, name: str = "matrix") -> Matrix:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise InvalidInputError(f"{name} must be a non-empty square matrix.")
    rows = tuple(_vector(row, f"{name} row") for row in values)
    size = len(rows)
    if any(len(row) != size for row in rows):
        raise InvalidInputError(f"{name} must be square.")
    return rows


def _matvec(matrix: Matrix, vector: Vector) -> Vector:
    if len(matrix) != len(vector):
        raise InvalidInputError("Matrix and vector dimensions do not match.")
    return tuple(_dot(row, vector) for row in matrix)


def _residual_norm(matrix: Matrix, x: Vector, b: Vector) -> float:
    return _norm(_subtract(_matvec(matrix, x), b))


def _linear_inputs(
    matrix: object, rhs: object, initial: object | None, tolerance: object, max_iterations: object
) -> tuple[Matrix, Vector, Vector, float, int]:
    a = _matrix(matrix)
    b = _vector(rhs, "rhs")
    if len(a) != len(b):
        raise InvalidInputError("Matrix and right-hand side dimensions do not match.")
    x = (0.0,) * len(b) if initial is None else _vector(initial, "initial")
    if len(x) != len(b):
        raise InvalidInputError("Initial guess has the wrong dimension.")
    return a, b, x, _positive(tolerance, "tolerance"), _iterations(max_iterations)


def jacobi(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> LinearSystemResult:
    """Solve Ax=b using Jacobi iteration; diagonal entries must be nonzero."""
    a, b, x, tol, count = _linear_inputs(matrix, rhs, initial, tolerance, max_iterations)
    if any(abs(a[i][i]) <= 1e-15 for i in range(len(b))):
        raise InvalidInputError("Jacobi requires nonzero diagonal entries.")
    for iteration in range(1, count + 1):
        next_x = tuple(
            (b[i] - math.fsum(a[i][j] * x[j] for j in range(len(b)) if j != i)) / a[i][i]
            for i in range(len(b))
        )
        residual = _residual_norm(a, next_x, b)
        x = next_x
        if residual <= tol:
            return LinearSystemResult(x, iteration, residual, True, "jacobi")
    raise ConvergenceError(f"Jacobi did not converge within {count} iterations.")


def gauss_seidel(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> LinearSystemResult:
    """Solve Ax=b using Gauss–Seidel iteration."""
    a, b, x, tol, count = _linear_inputs(matrix, rhs, initial, tolerance, max_iterations)
    if any(abs(a[i][i]) <= 1e-15 for i in range(len(b))):
        raise InvalidInputError("Gauss-Seidel requires nonzero diagonal entries.")
    current = list(x)
    for iteration in range(1, count + 1):
        for i in range(len(b)):
            left = math.fsum(a[i][j] * current[j] for j in range(i))
            right = math.fsum(a[i][j] * current[j] for j in range(i + 1, len(b)))
            current[i] = (b[i] - left - right) / a[i][i]
        x = tuple(current)
        residual = _residual_norm(a, x, b)
        if residual <= tol:
            return LinearSystemResult(x, iteration, residual, True, "gauss_seidel")
    raise ConvergenceError(f"Gauss-Seidel did not converge within {count} iterations.")


def _validate_symmetric_positive_definite(matrix: Matrix) -> None:
    """Validate positive definiteness with a Cholesky factorization."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = matrix[i][j] - math.fsum(
                lower[i][k] * lower[j][k] for k in range(j)
            )
            if i == j:
                if value <= 0.0:
                    raise InvalidInputError(
                        "Conjugate Gradient requires a positive-definite matrix."
                    )
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]


def conjugate_gradient(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 10_000,
) -> LinearSystemResult:
    """Solve a symmetric positive-definite system using conjugate gradients."""
    a, b, x, tol, count = _linear_inputs(matrix, rhs, initial, tolerance, max_iterations)
    n = len(b)
    for i in range(n):
        for j in range(n):
            if not math.isclose(a[i][j], a[j][i], rel_tol=1e-10, abs_tol=1e-12):
                raise InvalidInputError("Conjugate Gradient requires a symmetric matrix.")
    _validate_symmetric_positive_definite(a)
    residual = _subtract(b, _matvec(a, x))
    direction = residual
    residual_sq = _dot(residual, residual)
    if math.sqrt(residual_sq) <= tol:
        return LinearSystemResult(x, 0, math.sqrt(residual_sq), True, "conjugate_gradient")
    for iteration in range(1, count + 1):
        product = _matvec(a, direction)
        denominator = _dot(direction, product)
        if denominator <= 0.0:
            raise InvalidInputError("Conjugate Gradient requires a positive-definite matrix.")
        alpha = residual_sq / denominator
        x = _add(x, _scale(direction, alpha))
        next_residual = _subtract(residual, _scale(product, alpha))
        next_sq = _dot(next_residual, next_residual)
        residual_norm = math.sqrt(next_sq)
        if residual_norm <= tol:
            return LinearSystemResult(
                x, iteration, residual_norm, True, "conjugate_gradient"
            )
        beta = next_sq / residual_sq
        direction = _add(next_residual, _scale(direction, beta))
        residual, residual_sq = next_residual, next_sq
    raise ConvergenceError(f"Conjugate Gradient did not converge within {count} iterations.")


def _state_tuple(value: ScalarOrVector, name: str) -> tuple[float, ...]:
    if isinstance(value, bool):
        raise InvalidInputError(f"{name} must be a real number or a non-empty vector.")
    if isinstance(value, (int, float)):
        return (_real(value, name),)
    return _vector(value, name)


def _state_restore(values: tuple[float, ...], scalar: bool) -> ScalarOrVector:
    return values[0] if scalar else values


def _ode_solve(
    function: ODEFunction,
    t0: float,
    y0: ScalarOrVector,
    t_end: float,
    step_size: float,
    method: str,
) -> ODESolution:
    if not callable(function):
        raise InvalidInputError("function must be callable.")
    start = _real(t0, "t0")
    end = _real(t_end, "t_end")
    step = _positive(step_size, "step_size")
    scalar = isinstance(y0, (int, float)) and not isinstance(y0, bool)
    y = _state_tuple(y0, "y0")
    if start == end:
        return ODESolution((start,), (y0 if scalar else y,), method)
    direction = 1.0 if end > start else -1.0
    h_abs = step
    times = [start]
    values: list[ScalarOrVector] = [y0 if scalar else y]
    t = start

    def evaluate(time: float, state: tuple[float, ...]) -> tuple[float, ...]:
        argument = _state_restore(state, scalar)
        try:
            result = function(time, argument)
        except (ArithmeticError, ValueError, OverflowError) as exc:
            raise ConvergenceError(f"ODE function failed at t={time!r}.") from exc
        derivative_values = _state_tuple(result, "ODE derivative")
        if len(derivative_values) != len(state):
            raise InvalidInputError("ODE derivative dimension changed.")
        return derivative_values

    while direction * (end - t) > 0.0:
        h = direction * min(h_abs, abs(end - t))
        k1 = evaluate(t, y)
        if method == "euler":
            next_y = _add(y, _scale(k1, h))
        elif method == "heun":
            predictor = _add(y, _scale(k1, h))
            k2 = evaluate(t + h, predictor)
            next_y = _add(y, _scale(_add(k1, k2), h / 2.0))
        else:
            k2 = evaluate(t + h / 2.0, _add(y, _scale(k1, h / 2.0)))
            k3 = evaluate(t + h / 2.0, _add(y, _scale(k2, h / 2.0)))
            k4 = evaluate(t + h, _add(y, _scale(k3, h)))
            weighted = tuple(
                (a + 2.0 * b + 2.0 * c + d) / 6.0
                for a, b, c, d in zip(k1, k2, k3, k4)
            )
            next_y = _add(y, _scale(weighted, h))
        t += h
        y = next_y
        times.append(t)
        values.append(_state_restore(y, scalar))
        if len(times) > 1_000_002:
            raise InvalidInputError("Requested ODE solution would contain too many steps.")
    return ODESolution(tuple(times), tuple(values), method)


def euler(
    function: ODEFunction, t0: float, y0: ScalarOrVector, t_end: float, step_size: float
) -> ODESolution:
    """Solve y'=f(t,y) with the explicit Euler method."""
    return _ode_solve(function, t0, y0, t_end, step_size, "euler")


def heun(
    function: ODEFunction, t0: float, y0: ScalarOrVector, t_end: float, step_size: float
) -> ODESolution:
    """Solve y'=f(t,y) with Heun's (improved Euler) method."""
    return _ode_solve(function, t0, y0, t_end, step_size, "heun")


def runge_kutta4(
    function: ODEFunction, t0: float, y0: ScalarOrVector, t_end: float, step_size: float
) -> ODESolution:
    """Solve y'=f(t,y) with the classical fourth-order Runge–Kutta method."""
    return _ode_solve(function, t0, y0, t_end, step_size, "rk4")


def _finite_difference_gradient(objective: Objective, point: Vector) -> Vector:
    values: list[float] = []
    for index, coordinate in enumerate(point):
        step = math.sqrt(math.ulp(1.0)) * max(1.0, abs(coordinate))
        plus = list(point)
        minus = list(point)
        plus[index] += step
        minus[index] -= step
        values.append(
            (_evaluate_objective(objective, tuple(plus)) -
             _evaluate_objective(objective, tuple(minus))) / (2.0 * step)
        )
    return tuple(values)


def projected_gradient_descent(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    learning_rate: float = 0.01,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize an objective subject to coordinate-wise box constraints."""
    point, rate, tol, count = _validate_optimizer_inputs(
        initial, learning_rate, tolerance, max_iterations
    )
    if len(bounds) != len(point):
        raise InvalidInputError("bounds must contain one pair per variable.")
    checked: list[tuple[float | None, float | None]] = []
    for lower, upper in bounds:
        lo = None if lower is None else _real(lower, "lower bound")
        hi = None if upper is None else _real(upper, "upper bound")
        if lo is not None and hi is not None and lo > hi:
            raise InvalidInputError("A lower bound cannot exceed its upper bound.")
        checked.append((lo, hi))

    def project(candidate: Vector) -> Vector:
        projected: list[float] = []
        for value, (lo, hi) in zip(candidate, checked):
            if lo is not None:
                value = max(value, lo)
            if hi is not None:
                value = min(value, hi)
            projected.append(value)
        return tuple(projected)

    point = project(point)
    value = _evaluate_objective(objective, point)
    history = [value]
    for iteration in range(1, count + 1):
        grad = _evaluate_gradient(gradient, point)
        candidate = project(_subtract(point, _scale(grad, rate)))
        step_norm = _norm(_subtract(candidate, point))
        candidate_value = _evaluate_objective(objective, candidate)
        if candidate_value > value:
            trial_rate = rate
            for _ in range(30):
                trial_rate *= 0.5
                candidate = project(_subtract(point, _scale(grad, trial_rate)))
                candidate_value = _evaluate_objective(objective, candidate)
                if candidate_value <= value:
                    break
            else:
                raise ConvergenceError("Projected gradient descent could not find a decreasing step.")
            step_norm = _norm(_subtract(candidate, point))
        point, value = candidate, candidate_value
        history.append(value)
        if step_norm <= tol:
            final_gradient = _evaluate_gradient(gradient, point)
            return OptimizationResult(
                point, value, iteration, True, "projected_gradient_descent",
                _norm(final_gradient), tuple(history)
            )
    raise ConvergenceError(
        f"Projected Gradient Descent did not converge within {count} iterations."
    )


def penalty_method(
    objective: Objective,
    constraints: Sequence[Constraint],
    initial: Sequence[float],
    *,
    penalty: float = 10.0,
    penalty_growth: float = 10.0,
    outer_iterations: int = 8,
    inner_iterations: int = 5_000,
    learning_rate: float = 0.01,
    tolerance: float = 1e-6,
) -> OptimizationResult:
    """Approximately minimize with inequality constraints g(x)<=0.

    Uses a quadratic exterior penalty and central finite-difference gradients.
    """
    point = _vector(initial, "initial")
    if not callable(objective):
        raise InvalidInputError("objective must be callable.")
    if isinstance(constraints, (str, bytes)) or not isinstance(constraints, Sequence):
        raise InvalidInputError("constraints must be a sequence of callables.")
    if not constraints or any(not callable(item) for item in constraints):
        raise InvalidInputError("At least one callable constraint is required.")
    rho = _positive(penalty, "penalty")
    growth = _positive(penalty_growth, "penalty_growth")
    outer = _iterations(outer_iterations, "outer_iterations")
    inner = _iterations(inner_iterations, "inner_iterations")
    rate = _positive(learning_rate, "learning_rate")
    tol = _positive(tolerance, "tolerance")

    last_result: OptimizationResult | None = None
    for _ in range(outer):
        current_rho = rho

        def penalized(x: Vector, rho: float = current_rho) -> float:
            violation = math.fsum(
                max(0.0, _real(constraint(x), "constraint value")) ** 2
                for constraint in constraints
            )
            return _evaluate_objective(objective, x) + rho * violation

        def penalized_gradient(x: Vector) -> Vector:
            return _finite_difference_gradient(penalized, x)

        last_result = gradient_descent(
            penalized, penalized_gradient, point,
            learning_rate=rate, tolerance=tol, max_iterations=inner
        )
        point = last_result.point
        max_violation = max(
            max(0.0, _real(constraint(point), "constraint value"))
            for constraint in constraints
        )
        if max_violation <= tol:
            return OptimizationResult(
                point, _evaluate_objective(objective, point),
                last_result.iterations, True, "penalty_method",
                last_result.gradient_norm, last_result.history
            )
        rho *= growth

    raise ConvergenceError(
        "Penalty method did not satisfy constraints within the outer iteration budget."
    )


def backtracking_line_search(
    objective: Objective,
    point: Sequence[float],
    direction: Sequence[float],
    gradient: Sequence[float],
    *,
    initial_step: float = 1.0,
    contraction: float = 0.5,
    armijo: float = 1e-4,
    max_iterations: int = 50,
) -> float:
    """Return a step satisfying the Armijo sufficient-decrease condition."""
    x = _vector(point, "point")
    p = _vector(direction, "direction")
    g = _vector(gradient, "gradient")
    _same_length(x, p)
    _same_length(x, g)
    step = _positive(initial_step, "initial_step")
    factor = _real(contraction, "contraction")
    c1 = _real(armijo, "armijo")
    count = _iterations(max_iterations)
    if not 0.0 < factor < 1.0:
        raise InvalidInputError("contraction must be between zero and one.")
    if not 0.0 < c1 < 1.0:
        raise InvalidInputError("armijo must be between zero and one.")
    directional_derivative = _dot(g, p)
    if directional_derivative >= 0.0:
        raise InvalidInputError("direction must be a descent direction.")
    initial_value = _evaluate_objective(objective, x)
    for _ in range(count):
        candidate = _add(x, _scale(p, step))
        if _evaluate_objective(objective, candidate) <= (
            initial_value + c1 * step * directional_derivative
        ):
            return step
        step *= factor
    raise ConvergenceError("Backtracking line search failed to satisfy the Armijo condition.")


def bfgs(
    objective: Objective,
    gradient: GradientFunction,
    initial: Sequence[float],
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 1_000,
    initial_step: float = 1.0,
) -> OptimizationResult:
    """Minimize a smooth objective using inverse-Hessian BFGS updates."""
    point = _vector(initial, "initial")
    tol = _positive(tolerance, "tolerance")
    count = _iterations(max_iterations)
    step0 = _positive(initial_step, "initial_step")
    n = len(point)
    inverse_hessian = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    value = _evaluate_objective(objective, point)
    grad = _evaluate_gradient(gradient, point)
    history = [value]

    for iteration in range(1, count + 1):
        grad_norm = _norm(grad)
        if grad_norm <= tol:
            return OptimizationResult(
                point, value, iteration - 1, True, "bfgs", grad_norm, tuple(history)
            )
        direction = tuple(
            -math.fsum(inverse_hessian[i][j] * grad[j] for j in range(n))
            for i in range(n)
        )
        if _dot(direction, grad) >= 0.0:
            direction = _scale(grad, -1.0)
        step = backtracking_line_search(
            objective, point, direction, grad, initial_step=step0
        )
        next_point = _add(point, _scale(direction, step))
        next_grad = _evaluate_gradient(gradient, next_point)
        s = _subtract(next_point, point)
        y = _subtract(next_grad, grad)
        ys = _dot(y, s)

        if ys > 1e-14 * _norm(y) * _norm(s):
            rho = 1.0 / ys
            identity_minus_sy = [
                [
                    (1.0 if i == j else 0.0) - rho * s[i] * y[j]
                    for j in range(n)
                ]
                for i in range(n)
            ]
            identity_minus_ys = [
                [
                    (1.0 if i == j else 0.0) - rho * y[i] * s[j]
                    for j in range(n)
                ]
                for i in range(n)
            ]
            left_product = [
                [
                    math.fsum(identity_minus_sy[i][k] * inverse_hessian[k][j] for k in range(n))
                    for j in range(n)
                ]
                for i in range(n)
            ]
            updated = [
                [
                    math.fsum(left_product[i][k] * identity_minus_ys[k][j] for k in range(n))
                    + rho * s[i] * s[j]
                    for j in range(n)
                ]
                for i in range(n)
            ]
            inverse_hessian = updated

        next_value = _evaluate_objective(objective, next_point)
        point, grad, value = next_point, next_grad, next_value
        history.append(value)
        if _norm(s) <= tol:
            return OptimizationResult(
                point, value, iteration, True, "bfgs", _norm(grad), tuple(history)
            )

    raise ConvergenceError(f"BFGS did not converge within {count} iterations.")


def nesterov_accelerated_gradient(
    objective: Objective,
    gradient: GradientFunction,
    initial_point: Sequence[float],
    *,
    learning_rate: float = 0.01,
    momentum_coefficient: float = 0.9,
    tolerance: float = 1e-6,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize a differentiable objective using Nesterov look-ahead momentum."""
    point, rate, tol, count = _validate_optimizer_inputs(
        initial_point, learning_rate, tolerance, max_iterations
    )
    _evaluate_objective(objective, point)
    _evaluate_gradient(gradient, point)
    coefficient = _real(momentum_coefficient, "momentum_coefficient")
    if not 0.0 <= coefficient < 1.0:
        raise InvalidInputError("momentum_coefficient must be in [0, 1).")
    velocity = tuple(0.0 for _ in point)
    history = [_evaluate_objective(objective, point)]
    for iteration in range(1, count + 1):
        look_ahead = _add(point, _scale(velocity, coefficient))
        grad = _evaluate_gradient(gradient, look_ahead)
        velocity = _subtract(_scale(velocity, coefficient), _scale(grad, rate))
        point = _add(point, velocity)
        value = _evaluate_objective(objective, point)
        history.append(value)
        gradient_norm = _norm(_evaluate_gradient(gradient, point))
        if gradient_norm <= tol or _norm(velocity) <= tol:
            return OptimizationResult(point, value, iteration, True, "nesterov", gradient_norm, tuple(history))
    raise ConvergenceError(f"Nesterov accelerated gradient did not converge within {count} iterations.")


def coordinate_descent(
    objective: Objective,
    initial_point: Sequence[float],
    *,
    step_size: float = 0.1,
    tolerance: float = 1e-6,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize by greedily trying positive and negative moves along each axis."""
    if not callable(objective):
        raise InvalidInputError("objective must be callable.")
    point, step, tol, count = _vector(initial_point, "initial_point"), _positive(step_size, "step_size"), _positive(tolerance, "tolerance"), _iterations(max_iterations)
    value, history = _evaluate_objective(objective, point), [_evaluate_objective(objective, point)]
    for iteration in range(1, count + 1):
        previous = point
        for index in range(len(point)):
            candidates = []
            for direction in (-1.0, 1.0):
                candidate = list(point)
                candidate[index] += direction * step
                candidates.append((tuple(candidate), _evaluate_objective(objective, tuple(candidate))))
            next_point, candidate_value = min(candidates, key=lambda item: item[1])
            if candidate_value < value:
                point, value = next_point, candidate_value
        history.append(value)
        if _norm(_subtract(point, previous)) <= tol:
            gradient = _finite_difference_gradient(objective, point)
            return OptimizationResult(point, value, iteration, True, "coordinate_descent", _norm(gradient), tuple(history))
        step *= 0.99
    raise ConvergenceError(f"Coordinate descent did not converge within {count} iterations.")


def newton_optimization(
    objective: Objective,
    gradient: GradientFunction,
    hessian: Callable[[Vector], Sequence[Sequence[float]]],
    initial_point: Sequence[float],
    *,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> OptimizationResult:
    """Minimize using Newton steps with backtracking; Hessian must be nonsingular."""
    point, _, tol, count = _validate_optimizer_inputs(initial_point, 1.0, tolerance, max_iterations)
    _evaluate_objective(objective, point)
    _evaluate_gradient(gradient, point)
    if not callable(hessian):
        raise InvalidInputError("hessian must be callable.")
    history = [_evaluate_objective(objective, point)]
    for iteration in range(1, count + 1):
        grad = _evaluate_gradient(gradient, point)
        if _norm(grad) <= tol:
            return OptimizationResult(point, history[-1], iteration - 1, True, "newton", _norm(grad), tuple(history))
        matrix = _matrix(hessian(point), "hessian")
        if len(matrix) != len(point) or any(len(row) != len(point) for row in matrix):
            raise InvalidInputError("hessian must be a square matrix matching initial_point.")
        try:
            direction = _scale(conjugate_gradient(matrix, _scale(grad, -1.0), tolerance=tol).solution, 1.0)
        except (InvalidInputError, ConvergenceError) as exc:
            raise InvalidInputError("hessian must be symmetric positive definite near the solution.") from exc
        step = backtracking_line_search(objective, point, direction, grad)
        next_point = _add(point, _scale(direction, step))
        point = next_point
        history.append(_evaluate_objective(objective, point))
    raise ConvergenceError(f"Newton optimization did not converge within {count} iterations.")


__all__ = [
    "ConvergenceError",
    "InvalidInputError",
    "LinearSystemResult",
    "ODESolution",
    "OptimizationError",
    "OptimizationResult",
    "adam",
    "backtracking_line_search",
    "bfgs",
    "conjugate_gradient",
    "coordinate_descent",
    "euler",
    "gauss_seidel",
    "gradient_descent",
    "heun",
    "jacobi",
    "momentum",
    "nesterov_accelerated_gradient",
    "newton_optimization",
    "penalty_method",
    "projected_gradient_descent",
    "rmsprop",
    "runge_kutta4",
    "stochastic_gradient_descent",
]
