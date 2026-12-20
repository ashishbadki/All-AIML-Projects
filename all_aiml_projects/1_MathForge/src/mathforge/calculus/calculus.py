"""Pure-Python calculus utilities for MathForge.

This module intentionally uses only the Python standard library.

Coverage
--------
1. Limits and continuity.
2. Numerical differentiation and finite-difference error estimates.
3. Symbolic differentiation through a small expression tree.
4. Composite numerical integration.
5. Improper/adaptive/Gaussian integration.
6. Multivariable derivatives and basic gradient-based optimization.

Numerical caveat
----------------
Numerical algorithms produce approximations. They cannot prove the existence of
a limit, classify every pathological discontinuity, or guarantee convergence
for arbitrary user-supplied functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

ScalarFunction: TypeAlias = Callable[[float], float]
VectorFunction: TypeAlias = Callable[[tuple[float, ...]], float]
LimitDirection: TypeAlias = Literal["left", "right", "both"]
DifferenceMethod: TypeAlias = Literal["forward", "backward", "central"]
RiemannMethod: TypeAlias = Literal["left", "right", "midpoint"]


# ---------------------------------------------------------------------------
# Exceptions and shared validation
# ---------------------------------------------------------------------------

class CalculusError(Exception):
    """Base exception for calculus operations."""


class InvalidInputError(CalculusError, ValueError):
    """Raised when an argument is invalid."""


class LimitError(CalculusError):
    """Raised when a numerical limit cannot be estimated."""


class LimitDoesNotExistError(LimitError):
    """Raised when finite one-sided limits do not agree."""


class DifferentiationError(CalculusError):
    """Raised when numerical differentiation fails."""


class IntegrationError(CalculusError):
    """Raised when numerical integration fails."""


class SymbolicDifferentiationError(CalculusError):
    """Raised for unsupported symbolic operations."""


class OptimizationError(CalculusError):
    """Raised when an optimization procedure fails."""


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise InvalidInputError(f"{name} must be finite.")
    return result


def _positive_number(value: object, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0.0:
        raise InvalidInputError(f"{name} must be greater than zero.")
    return result


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidInputError(f"{name} must be a positive integer.")
    return value


def _validate_max_iterations(value: object) -> int:
    """Validate the minimum iteration budget required by limit estimation."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 4:
        raise InvalidInputError("max_iterations must be an integer greater than or equal to 4.")
    return value


def _validate_function(func: object) -> None:
    if not callable(func):
        raise InvalidInputError("func must be callable.")


def _evaluate(func: ScalarFunction, x: float) -> float:
    try:
        value = func(x)
    except (ArithmeticError, ValueError, OverflowError) as exc:
        raise CalculusError(f"Function evaluation failed at x={x}.") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculusError("Function must return a real scalar.")
    result = float(value)
    if not math.isfinite(result):
        raise CalculusError(f"Function returned a non-finite value at x={x}.")
    return result


def _validate_vector(point: Sequence[float], name: str = "point") -> tuple[float, ...]:
    if isinstance(point, (str, bytes)) or not isinstance(point, Sequence):
        raise InvalidInputError(f"{name} must be a sequence of real numbers.")
    if len(point) == 0:
        raise InvalidInputError(f"{name} cannot be empty.")
    return tuple(_finite_number(v, f"{name}[{i}]") for i, v in enumerate(point))


# ===========================================================================
# PHASE 1 — LIMITS AND CONTINUITY
# ===========================================================================

def _one_sided_limit(
    func: ScalarFunction,
    point: float,
    direction: Literal["left", "right"],
    initial_step: float,
    tolerance: float,
    max_iterations: int,
) -> float:
    """Estimate a one-sided limit using successive samples and extrapolation."""
    sign = -1.0 if direction == "left" else 1.0
    estimates: list[float] = []
    step = initial_step
    for _ in range(max_iterations):
        x1 = point + sign * step
        x2 = point + sign * step * 0.5
        try:
            y1 = _evaluate(func, x1)
            y2 = _evaluate(func, x2)
        except CalculusError:
            step *= 0.5
            continue

        # First-order Richardson extrapolation. It is effective for smooth
        # functions with a regular local expansion.
        estimate = 2.0 * y2 - y1
        if math.isfinite(estimate):
            estimates.append(estimate)
            if len(estimates) >= 3:
                previous, current = estimates[-2], estimates[-1]
                scale = max(1.0, abs(previous), abs(current))
                if abs(current - previous) <= tolerance * scale:
                    return current
        step *= 0.5
        if point + sign * step == point:
            break

    if len(estimates) >= 2:
        previous, current = estimates[-2], estimates[-1]
        scale = max(1.0, abs(previous), abs(current))
        if abs(current - previous) <= 10.0 * tolerance * scale:
            return current
    raise LimitError(f"Could not estimate the {direction}-hand limit at x={point}.")


def left_limit(
    func: ScalarFunction,
    point: float,
    *,
    initial_step: float = 1.0,
    tolerance: float = 1e-6,
    max_iterations: int = 50,
) -> float:
    """Estimate the limit as x approaches point from the left."""
    _validate_function(func)
    point = _finite_number(point, "point")
    initial_step = _positive_number(initial_step, "initial_step")
    tolerance = _positive_number(tolerance, "tolerance")
    max_iterations = _validate_max_iterations(max_iterations)
    return _one_sided_limit(func, point, "left", initial_step, tolerance, max_iterations)


def right_limit(
    func: ScalarFunction,
    point: float,
    *,
    initial_step: float = 1.0,
    tolerance: float = 1e-6,
    max_iterations: int = 50,
) -> float:
    """Estimate the limit as x approaches point from the right."""
    _validate_function(func)
    point = _finite_number(point, "point")
    initial_step = _positive_number(initial_step, "initial_step")
    tolerance = _positive_number(tolerance, "tolerance")
    max_iterations = _validate_max_iterations(max_iterations)
    return _one_sided_limit(func, point, "right", initial_step, tolerance, max_iterations)


def _limits_agree(left: float, right: float, tolerance: float) -> bool:
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def limit(
    func: ScalarFunction,
    point: float,
    *,
    direction: LimitDirection = "both",
    initial_step: float = 1.0,
    tolerance: float = 1e-6,
    max_iterations: int = 50,
) -> float:
    """Estimate a one-sided or two-sided finite limit.

    A two-sided limit is returned only when both numerical one-sided estimates
    agree within tolerance.
    """
    _validate_function(func)
    point = _finite_number(point, "point")
    initial_step = _positive_number(initial_step, "initial_step")
    tolerance = _positive_number(tolerance, "tolerance")
    max_iterations = _validate_max_iterations(max_iterations)
    if direction not in ("left", "right", "both"):
        raise InvalidInputError("direction must be 'left', 'right', or 'both'.")
    if direction == "left":
        return _one_sided_limit(func, point, "left", initial_step, tolerance, max_iterations)
    if direction == "right":
        return _one_sided_limit(func, point, "right", initial_step, tolerance, max_iterations)
    try:
        left = _one_sided_limit(func, point, "left", initial_step, tolerance, max_iterations)
        right = _one_sided_limit(func, point, "right", initial_step, tolerance, max_iterations)
    except LimitError as exc:
        raise LimitDoesNotExistError(
            f"Could not establish a finite two-sided limit at x={point}."
        ) from exc
    if not _limits_agree(left, right, tolerance):
        raise LimitDoesNotExistError(
            f"Left-hand limit ({left}) and right-hand limit ({right}) do not agree at x={point}."
        )
    return (left + right) / 2.0


def is_continuous(
    func: ScalarFunction,
    point: float,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Numerically test continuity at a point."""
    _validate_function(func)
    point = _finite_number(point, "point")
    tolerance = _positive_number(tolerance, "tolerance")
    try:
        value = _evaluate(func, point)
        estimated_limit = limit(func, point, tolerance=tolerance)
    except CalculusError:
        return False
    return math.isclose(value, estimated_limit, rel_tol=tolerance, abs_tol=tolerance)


def detect_discontinuity(
    func: ScalarFunction,
    point: float,
    *,
    tolerance: float = 1e-5,
) -> str:
    """Heuristically classify a discontinuity at a point.

    Possible results: continuous, removable, jump, infinite_or_unbounded,
    oscillatory_or_unresolved, undefined_or_unresolved.
    """
    _validate_function(func)
    point = _finite_number(point, "point")
    tolerance = _positive_number(tolerance, "tolerance")
    try:
        at_point = _evaluate(func, point)
        point_defined = True
    except CalculusError:
        at_point = math.nan
        point_defined = False

    try:
        left = _one_sided_limit(func, point, "left", 1.0, tolerance, 50)
    except LimitError:
        left = None
    try:
        right = _one_sided_limit(func, point, "right", 1.0, tolerance, 50)
    except LimitError:
        right = None

    if left is not None and right is not None:
        if _limits_agree(left, right, tolerance):
            if point_defined and math.isclose(at_point, (left + right) / 2.0,
                                              rel_tol=tolerance, abs_tol=tolerance):
                return "continuous"
            return "removable"
        return "jump"

    # Probe growth near the point. This is a heuristic, not a proof of an
    # infinite limit (oscillatory and rapidly varying functions can fool it).
    magnitudes: list[float] = []
    for exponent in range(2, 9):
        h = 10.0 ** (-exponent)
        for x in (point - h, point + h):
            try:
                magnitudes.append(abs(_evaluate(func, x)))
            except CalculusError:
                pass
    if len(magnitudes) >= 4:
        tail = magnitudes[-4:]
        if all(math.isfinite(v) for v in tail) and tail[-1] > 1e6 and tail[-1] > 4 * max(tail[0], 1e-15):
            return "infinite_or_unbounded"
    if left is None and right is None:
        return "oscillatory_or_unresolved"
    return "undefined_or_unresolved"


# ===========================================================================
# PHASE 2 — NUMERICAL DIFFERENTIATION
# ===========================================================================

def derivative(
    func: ScalarFunction,
    x: float,
    *,
    h: float | None = None,
    method: DifferenceMethod = "central",
) -> float:
    """Approximate the first derivative using a finite difference."""
    _validate_function(func)
    x = _finite_number(x, "x")
    step = h if h is not None else math.sqrt(math.ulp(1.0)) * max(1.0, abs(x))
    step = _positive_number(step, "h")
    if method == "forward":
        return (_evaluate(func, x + step) - _evaluate(func, x)) / step
    if method == "backward":
        return (_evaluate(func, x) - _evaluate(func, x - step)) / step
    if method == "central":
        return (_evaluate(func, x + step) - _evaluate(func, x - step)) / (2.0 * step)
    raise InvalidInputError("method must be 'forward', 'backward', or 'central'.")


def second_derivative(func: ScalarFunction, x: float, *, h: float | None = None) -> float:
    """Approximate the second derivative with a central difference."""
    _validate_function(func)
    x = _finite_number(x, "x")
    step = h if h is not None else math.ulp(1.0) ** 0.25 * max(1.0, abs(x))
    step = _positive_number(step, "h")
    return (_evaluate(func, x + step) - 2.0 * _evaluate(func, x)
            + _evaluate(func, x - step)) / (step * step)


def nth_derivative(
    func: ScalarFunction,
    x: float,
    order: int,
    *,
    h: float = 1e-3,
) -> float:
    """Approximate an arbitrary non-negative derivative order.

    Uses the central finite-difference stencil generated by binomial
    coefficients. Accuracy deteriorates for high orders and small step sizes.
    """
    _validate_function(func)
    x = _finite_number(x, "x")
    order = _positive_int(order, "order") if order != 0 else 0
    h = _positive_number(h, "h")
    if order == 0:
        return _evaluate(func, x)
    total = 0.0
    denominator = (2.0 * h) ** order
    for k in range(order + 1):
        coefficient = (-1) ** k * math.comb(order, k)
        sample = x + (order - 2 * k) * h
        total += coefficient * _evaluate(func, sample)
    return total / denominator


@dataclass(frozen=True)
class DerivativeEstimate:
    """Derivative estimate together with a simple error indicator."""

    value: float
    estimated_error: float
    step: float
    method: str


def derivative_with_error(
    func: ScalarFunction,
    x: float,
    *,
    h: float = 1e-3,
    method: DifferenceMethod = "central",
) -> DerivativeEstimate:
    """Estimate derivative and error using step halving and Richardson."""
    h = _positive_number(h, "h")
    coarse = derivative(func, x, h=h, method=method)
    fine = derivative(func, x, h=h / 2.0, method=method)
    order = 2 if method == "central" else 1
    divisor = (2.0 ** order) - 1.0
    correction = (fine - coarse) / divisor
    return DerivativeEstimate(fine + correction, abs(correction), h / 2.0, method)


def derivative_error_analysis(
    func: ScalarFunction,
    x: float,
    *,
    steps: Sequence[float] = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5),
    method: DifferenceMethod = "central",
) -> tuple[DerivativeEstimate, ...]:
    """Return derivative estimates for a sequence of step sizes."""
    if not steps:
        raise InvalidInputError("steps cannot be empty.")
    validated_steps = tuple(_positive_number(step, "step") for step in steps)
    values = tuple(derivative(func, x, h=step, method=method) for step in validated_steps)
    estimates: list[DerivativeEstimate] = []
    for index, (step, value) in enumerate(zip(validated_steps, values, strict=True)):
        if index + 1 < len(values):
            error = abs(value - values[index + 1])
        elif index > 0:
            error = abs(value - values[index - 1])
        else:
            error = 0.0
        estimates.append(DerivativeEstimate(value, error, step, method))
    return tuple(estimates)


# ===========================================================================
# PHASE 3 — SYMBOLIC DIFFERENTIATION
# ===========================================================================

@dataclass(frozen=True)
class Expr:
    """A small immutable symbolic expression node."""

    op: str
    args: tuple[Expr | float | str, ...]

    def __add__(self, other: object) -> Expr:
        return Expr("add", (self, as_expr(other)))

    def __radd__(self, other: object) -> Expr:
        return as_expr(other) + self

    def __sub__(self, other: object) -> Expr:
        return Expr("sub", (self, as_expr(other)))

    def __rsub__(self, other: object) -> Expr:
        return as_expr(other) - self

    def __mul__(self, other: object) -> Expr:
        return Expr("mul", (self, as_expr(other)))

    def __rmul__(self, other: object) -> Expr:
        return as_expr(other) * self

    def __truediv__(self, other: object) -> Expr:
        return Expr("div", (self, as_expr(other)))

    def __rtruediv__(self, other: object) -> Expr:
        return as_expr(other) / self

    def __pow__(self, other: object) -> Expr:
        return Expr("pow", (self, as_expr(other)))

    def __rpow__(self, other: object) -> Expr:
        return as_expr(other) ** self

    def __neg__(self) -> Expr:
        return Expr("neg", (self,))

    def differentiate(self, variable: str = "x") -> Expr:
        """Differentiate this expression using standard calculus rules."""
        if self.op == "constant":
            return Expr("constant", (0.0,))
        if self.op == "variable":
            return Expr("constant", (1.0 if self.args[0] == variable else 0.0,))
        a = cast(Expr, self.args[0])
        if self.op == "neg":
            return -_differentiate(a, variable)
        if self.op == "func":
            name = str(self.args[0])
            inner = self.args[1]
            d_inner = _differentiate(inner, variable)
            if name == "sin":
                return cos(inner) * d_inner
            if name == "cos":
                return -sin(inner) * d_inner
            if name == "tan":
                return (1.0 / (cos(inner) ** 2)) * d_inner
            if name == "exp":
                return exp(inner) * d_inner
            if name == "log":
                return d_inner / inner
            if name == "sqrt":
                return d_inner / (2.0 * sqrt(inner))
            raise SymbolicDifferentiationError(f"Unsupported function: {name}")
        b = cast(Expr, self.args[1])
        da, db = _differentiate(a, variable), _differentiate(b, variable)
        if self.op == "add":
            return da + db
        if self.op == "sub":
            return da - db
        if self.op == "mul":
            return da * b + a * db
        if self.op == "div":
            return (da * b - a * db) / (b ** 2)
        if self.op == "pow":
            if isinstance(b, Expr) and b.op == "constant":
                exponent = cast(float, b.args[0])
                return exponent * (a ** (exponent - 1.0)) * da
            # General u(x)^v(x): u^v * (v' ln(u) + v*u'/u).
            return (self * (db * log(a) + b * da / a))
        raise SymbolicDifferentiationError(f"Unsupported expression operation: {self.op}")

    def evaluate(self, **values: float) -> float:
        """Evaluate expression with variable values supplied by keyword."""
        if self.op == "constant":
            return cast(float, self.args[0])
        if self.op == "variable":
            name = str(self.args[0])
            if name not in values:
                raise InvalidInputError(f"Missing value for variable {name!r}.")
            return _finite_number(values[name], name)
        if self.op == "neg":
            return -_eval_expr(self.args[0], values)
        if self.op == "func":
            name = str(self.args[0])
            inner_value = _eval_expr(self.args[1], values)
            functions = {"sin": math.sin, "cos": math.cos, "tan": math.tan,
                         "exp": math.exp, "log": math.log, "sqrt": math.sqrt}
            return functions[name](inner_value)
        a = _eval_expr(self.args[0], values)
        if self.op == "add":
            return a + _eval_expr(self.args[1], values)
        if self.op == "sub":
            return a - _eval_expr(self.args[1], values)
        if self.op == "mul":
            return a * _eval_expr(self.args[1], values)
        if self.op == "div":
            return a / _eval_expr(self.args[1], values)
        if self.op == "pow":
            return a ** _eval_expr(self.args[1], values)
        raise SymbolicDifferentiationError(f"Unknown expression operation: {self.op}")

    def __str__(self) -> str:
        if self.op == "constant":
            return str(self.args[0])
        if self.op == "variable":
            return str(self.args[0])
        if self.op == "neg":
            return f"(-{self.args[0]})"
        if self.op == "func":
            return f"{self.args[0]}({self.args[1]})"
        symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "**"}
        if self.op in symbols:
            return f"({self.args[0]} {symbols[self.op]} {self.args[1]})"
        return f"Expr({self.op!r}, {self.args!r})"


def as_expr(value: object) -> Expr:
    """Convert a real constant or existing expression to an ``Expr``."""
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError("Symbolic expressions can combine Expr objects and real constants.")
    return Expr("constant", (float(value),))


def variable(name: str = "x") -> Expr:
    """Create a symbolic variable with a valid Python identifier name."""
    if not isinstance(name, str) or not name.isidentifier():
        raise InvalidInputError("Variable name must be a valid identifier.")
    return Expr("variable", (name,))


def _differentiate(value: Expr | float | str, variable_name: str) -> Expr:
    if not isinstance(value, Expr):
        return as_expr(value).differentiate(variable_name)
    return value.differentiate(variable_name)


def _eval_expr(value: Expr | float | str, values: dict[str, float]) -> float:
    if isinstance(value, Expr):
        return value.evaluate(**values)
    return float(value)


def _function(name: str, value: object) -> Expr:
    return Expr("func", (name, as_expr(value)))


def sin(value: object) -> Expr:
    """Create a symbolic sine expression."""
    return _function("sin", value)


def cos(value: object) -> Expr:
    """Create a symbolic cosine expression."""
    return _function("cos", value)


def tan(value: object) -> Expr:
    """Create a symbolic tangent expression."""
    return _function("tan", value)


def exp(value: object) -> Expr:
    """Create a symbolic exponential expression."""
    return _function("exp", value)


def log(value: object) -> Expr:
    """Create a symbolic natural-logarithm expression."""
    return _function("log", value)


def sqrt(value: object) -> Expr:
    """Create a symbolic square-root expression."""
    return _function("sqrt", value)


def symbolic_derivative(expression: Expr, variable_name: str = "x") -> Expr:
    """Return the symbolic first derivative of an Expr."""
    if not isinstance(expression, Expr):
        raise InvalidInputError("expression must be an Expr.")
    if not isinstance(variable_name, str) or not variable_name.isidentifier():
        raise InvalidInputError("variable_name must be a valid identifier.")
    return expression.differentiate(variable_name)


# ===========================================================================
# PHASE 4 — COMPOSITE NUMERICAL INTEGRATION
# ===========================================================================

def _integration_setup(
    func: ScalarFunction, a: float, b: float, n: int
) -> tuple[float, float, int]:
    _validate_function(func)
    a = _finite_number(a, "a")
    b = _finite_number(b, "b")
    n = _positive_int(n, "n")
    if a == b:
        return a, b, n
    return a, b, n


def riemann_sum(
    func: ScalarFunction,
    a: float,
    b: float,
    *,
    n: int = 1000,
    method: RiemannMethod = "midpoint",
) -> float:
    """Compute a left-, right-, or midpoint-rule Riemann sum."""
    a, b, n = _integration_setup(func, a, b, n)
    if method not in ("left", "right", "midpoint"):
        raise InvalidInputError("method must be 'left', 'right', or 'midpoint'.")
    if a == b:
        return 0.0
    width = (b - a) / n
    total = 0.0
    for i in range(n):
        if method == "left":
            x = a + i * width
        elif method == "right":
            x = a + (i + 1) * width
        else:
            x = a + (i + 0.5) * width
        total += _evaluate(func, x)
    return total * width


def trapezoidal_rule(func: ScalarFunction, a: float, b: float, *, n: int = 1000) -> float:
    """Composite trapezoidal integration."""
    a, b, n = _integration_setup(func, a, b, n)
    if a == b:
        return 0.0
    h = (b - a) / n
    total = 0.5 * (_evaluate(func, a) + _evaluate(func, b))
    for i in range(1, n):
        total += _evaluate(func, a + i * h)
    return total * h


def simpsons_rule(func: ScalarFunction, a: float, b: float, *, n: int = 1000) -> float:
    """Composite Simpson 1/3 rule; n must be even."""
    a, b, n = _integration_setup(func, a, b, n)
    if n % 2 != 0:
        raise InvalidInputError("Simpson's rule requires an even number of subintervals.")
    if a == b:
        return 0.0
    h = (b - a) / n
    total = _evaluate(func, a) + _evaluate(func, b)
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * _evaluate(func, a + i * h)
    return total * h / 3.0


def integrate(
    func: ScalarFunction,
    a: float,
    b: float,
    *,
    method: Literal["riemann", "trapezoid", "simpson"] = "simpson",
    n: int = 1000,
) -> float:
    """Convenience interface for finite-interval numerical integration."""
    if method == "riemann":
        return riemann_sum(func, a, b, n=n, method="midpoint")
    if method == "trapezoid":
        return trapezoidal_rule(func, a, b, n=n)
    if method == "simpson":
        return simpsons_rule(func, a, b, n=n)
    raise InvalidInputError("method must be 'riemann', 'trapezoid', or 'simpson'.")


# ===========================================================================
# PHASE 5 — ADVANCED INTEGRATION
# ===========================================================================

@dataclass(frozen=True)
class IntegrationEstimate:
    """Numerical integral and its estimated absolute error."""

    value: float
    estimated_error: float
    evaluations: int


def adaptive_simpson(
    func: ScalarFunction,
    a: float,
    b: float,
    *,
    tolerance: float = 1e-8,
    max_depth: int = 20,
) -> IntegrationEstimate:
    """Adaptive Simpson quadrature with recursive interval subdivision."""
    _validate_function(func)
    a = _finite_number(a, "a")
    b = _finite_number(b, "b")
    tolerance = _positive_number(tolerance, "tolerance")
    max_depth = _positive_int(max_depth, "max_depth")
    if a == b:
        return IntegrationEstimate(0.0, 0.0, 0)
    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0
    evaluations = 0

    def f(x: float) -> float:
        nonlocal evaluations
        evaluations += 1
        return _evaluate(func, x)

    def simpson(left: float, right: float, fl: float, fm: float, fr: float) -> float:
        return (right - left) * (fl + 4.0 * fm + fr) / 6.0

    left, right = a, b
    middle = (left + right) / 2.0
    fl, fm, fr = f(left), f(middle), f(right)
    whole = simpson(left, right, fl, fm, fr)

    def recurse(
        lo: float, hi: float, f_lo: float, f_mid: float, f_hi: float,
        estimate: float, tol: float, depth: int,
    ) -> tuple[float, float]:
        mid = (lo + hi) / 2.0
        lmid, rmid = (lo + mid) / 2.0, (mid + hi) / 2.0
        f_lmid, f_rmid = f(lmid), f(rmid)
        left_est = simpson(lo, mid, f_lo, f_lmid, f_mid)
        right_est = simpson(mid, hi, f_mid, f_rmid, f_hi)
        combined = left_est + right_est
        error = abs(combined - estimate) / 15.0
        if depth <= 0 or error <= tol:
            return combined + (combined - estimate) / 15.0, error
        lv, le = recurse(lo, mid, f_lo, f_lmid, f_mid, left_est, tol / 2.0, depth - 1)
        rv, re = recurse(mid, hi, f_mid, f_rmid, f_hi, right_est, tol / 2.0, depth - 1)
        return lv + rv, le + re

    value, error = recurse(a, b, fl, fm, fr, whole, tolerance, max_depth)
    return IntegrationEstimate(sign * value, error, evaluations)


def gaussian_quadrature(
    func: ScalarFunction,
    a: float,
    b: float,
    *,
    order: int = 5,
) -> float:
    """Gauss-Legendre quadrature for orders 2 through 5."""
    _validate_function(func)
    a = _finite_number(a, "a")
    b = _finite_number(b, "b")
    rules: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
        2: ((-0.5773502691896257, 0.5773502691896257), (1.0, 1.0)),
        3: ((-0.7745966692414834, 0.0, 0.7745966692414834),
            (0.5555555555555556, 0.8888888888888888, 0.5555555555555556)),
        4: ((-0.8611363115940526, -0.3399810435848563,
             0.3399810435848563, 0.8611363115940526),
            (0.3478548451374538, 0.6521451548625461,
             0.6521451548625461, 0.3478548451374538)),
        5: ((-0.9061798459386640, -0.5384693101056831, 0.0,
             0.5384693101056831, 0.9061798459386640),
            (0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
             0.4786286704993665, 0.2369268850561891)),
    }
    if order not in rules:
        raise InvalidInputError("Gaussian quadrature order must be 2, 3, 4, or 5.")
    if a == b:
        return 0.0
    nodes, weights = rules[order]
    midpoint = (a + b) / 2.0
    half_width = (b - a) / 2.0
    return half_width * sum(
        weight * _evaluate(func, midpoint + half_width * node)
        for node, weight in zip(nodes, weights, strict=True)
    )


def improper_integral(
    func: ScalarFunction,
    a: float,
    b: float,
    *,
    tolerance: float = 1e-8,
    max_depth: int = 20,
) -> IntegrationEstimate:
    """Approximate improper integrals using variable transformations.

    Supports finite endpoints, one infinite endpoint, or both infinite
    endpoints. Endpoint singularities on finite intervals are not automatically
    regularized; use an appropriate substitution in the supplied integrand.
    """
    tolerance = _positive_number(tolerance, "tolerance")
    max_depth = _positive_int(max_depth, "max_depth")
    if math.isnan(a) or math.isnan(b) or a == b:
        if a == b:
            return IntegrationEstimate(0.0, 0.0, 0)
        raise InvalidInputError("Bounds cannot be NaN.")
    if math.isinf(a) and math.isinf(b):
        # Split at zero; x = tan(pi*(t-1/2)) maps (0,1) to R.
        def transformed(t: float) -> float:
            angle = math.pi * (t - 0.5)
            cosine = math.cos(angle)
            x = math.tan(angle)
            return _evaluate(func, x) * math.pi / (cosine * cosine)
        return adaptive_simpson(transformed, 1e-10, 1.0 - 1e-10,
                                tolerance=tolerance, max_depth=max_depth)
    if math.isinf(b):
        if b < 0:
            raise InvalidInputError("For a negative-infinite upper bound, reverse the bounds.")
        start = _finite_number(a, "a")
        # x = start + t/(1-t), t in [0,1).
        def transformed(t: float) -> float:
            denominator = 1.0 - t
            x = start + t / denominator
            return _evaluate(func, x) / (denominator * denominator)
        return adaptive_simpson(transformed, 0.0, 1.0 - 1e-10,
                                tolerance=tolerance, max_depth=max_depth)
    if math.isinf(a):
        if a > 0:
            raise InvalidInputError("For a positive-infinite lower bound, reverse the bounds.")
        end = _finite_number(b, "b")
        # x = end - t/(1-t), t in [0,1).
        def transformed(t: float) -> float:
            denominator = 1.0 - t
            x = end - t / denominator
            return _evaluate(func, x) / (denominator * denominator)
        result = adaptive_simpson(transformed, 0.0, 1.0 - 1e-10,
                                  tolerance=tolerance, max_depth=max_depth)
        return IntegrationEstimate(-result.value, result.estimated_error, result.evaluations)
    return adaptive_simpson(func, float(a), float(b),
                            tolerance=tolerance, max_depth=max_depth)


# ===========================================================================
# PHASE 6 — MULTIVARIABLE CALCULUS AND APPLICATIONS
# ===========================================================================

def partial_derivative(
    func: VectorFunction,
    point: Sequence[float],
    variable_index: int,
    *,
    h: float = 1e-5,
) -> float:
    """Central finite-difference partial derivative."""
    _validate_function(func)
    coordinates = _validate_vector(point)
    h = _positive_number(h, "h")
    if isinstance(variable_index, bool) or not isinstance(variable_index, int):
        raise InvalidInputError("variable_index must be an integer.")
    if not 0 <= variable_index < len(coordinates):
        raise InvalidInputError("variable_index is outside the point dimension.")
    plus, minus = list(coordinates), list(coordinates)
    plus[variable_index] += h
    minus[variable_index] -= h
    return (_finite_number(func(tuple(plus)), "function result")
            - _finite_number(func(tuple(minus)), "function result")) / (2.0 * h)


def gradient(
    func: VectorFunction,
    point: Sequence[float],
    *,
    h: float = 1e-5,
) -> tuple[float, ...]:
    """Return the numerical gradient at a point."""
    coordinates = _validate_vector(point)
    return tuple(partial_derivative(func, coordinates, i, h=h)
                 for i in range(len(coordinates)))


def jacobian(
    functions: Sequence[VectorFunction],
    point: Sequence[float],
    *,
    h: float = 1e-5,
) -> tuple[tuple[float, ...], ...]:
    """Return the Jacobian matrix of a vector-valued function sequence."""
    if not functions:
        raise InvalidInputError("functions cannot be empty.")
    return tuple(gradient(function, point, h=h) for function in functions)


def hessian(
    func: VectorFunction,
    point: Sequence[float],
    *,
    h: float = 1e-4,
) -> tuple[tuple[float, ...], ...]:
    """Approximate the Hessian using second-order finite differences."""
    _validate_function(func)
    coordinates = _validate_vector(point)
    h = _positive_number(h, "h")
    dimension = len(coordinates)
    center = _finite_number(func(coordinates), "function result")
    result = [[0.0] * dimension for _ in range(dimension)]
    for i in range(dimension):
        plus, minus = list(coordinates), list(coordinates)
        plus[i] += h
        minus[i] -= h
        result[i][i] = (
            _finite_number(func(tuple(plus)), "function result")
            - 2.0 * center
            + _finite_number(func(tuple(minus)), "function result")
        ) / (h * h)
        for j in range(i + 1, dimension):
            pp, pm, mp, mm = (list(coordinates) for _ in range(4))
            pp[i] += h; pp[j] += h
            pm[i] += h; pm[j] -= h
            mp[i] -= h; mp[j] += h
            mm[i] -= h; mm[j] -= h
            value = (
                _finite_number(func(tuple(pp)), "function result")
                - _finite_number(func(tuple(pm)), "function result")
                - _finite_number(func(tuple(mp)), "function result")
                + _finite_number(func(tuple(mm)), "function result")
            ) / (4.0 * h * h)
            result[i][j] = value
            result[j][i] = value
    return tuple(tuple(row) for row in result)


def directional_derivative(
    func: VectorFunction,
    point: Sequence[float],
    direction: Sequence[float],
    *,
    h: float = 1e-5,
    normalize: bool = True,
) -> float:
    """Approximate derivative in a direction."""
    coordinates = _validate_vector(point)
    vector = _validate_vector(direction, "direction")
    if len(coordinates) != len(vector):
        raise InvalidInputError("point and direction must have equal dimensions.")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise InvalidInputError("direction cannot be the zero vector.")
    if normalize:
        vector = tuple(value / norm for value in vector)
    h = _positive_number(h, "h")
    plus = tuple(x + h * d for x, d in zip(coordinates, vector, strict=True))
    minus = tuple(x - h * d for x, d in zip(coordinates, vector, strict=True))
    return (_finite_number(func(plus), "function result")
            - _finite_number(func(minus), "function result")) / (2.0 * h)


@dataclass(frozen=True)
class OptimizationResult:
    """Result returned by gradient_descent."""

    point: tuple[float, ...]
    value: float
    iterations: int
    converged: bool


def gradient_descent(
    func: VectorFunction,
    initial_point: Sequence[float],
    *,
    learning_rate: float = 0.01,
    tolerance: float = 1e-7,
    max_iterations: int = 10_000,
) -> OptimizationResult:
    """Minimize a differentiable scalar function using gradient descent.

    This basic fixed-step algorithm is educational; it does not guarantee
    convergence for every objective or learning rate.
    """
    _validate_function(func)
    point = _validate_vector(initial_point, "initial_point")
    learning_rate = _positive_number(learning_rate, "learning_rate")
    tolerance = _positive_number(tolerance, "tolerance")
    max_iterations = _validate_max_iterations(max_iterations)
    value = _finite_number(func(point), "function result")
    for iteration in range(1, max_iterations + 1):
        grad = gradient(func, point)
        norm = math.sqrt(sum(component * component for component in grad))
        if norm <= tolerance:
            return OptimizationResult(point, value, iteration - 1, True)
        candidate = tuple(
            coordinate - learning_rate * component
            for coordinate, component in zip(point, grad, strict=True)
        )
        candidate_value = _finite_number(func(candidate), "function result")
        if candidate_value > value and learning_rate > 1e-12:
            # A simple backtracking safeguard.
            learning_rate *= 0.5
            continue
        point, value = candidate, candidate_value
    grad = gradient(func, point)
    converged = math.sqrt(sum(component * component for component in grad)) <= tolerance
    return OptimizationResult(point, value, max_iterations, converged)


__all__ = [
    "CalculusError",
    "DerivativeEstimate",
    "DifferentiationError",
    "Expr",
    "IntegrationError",
    "IntegrationEstimate",
    "InvalidInputError",
    "LimitDoesNotExistError",
    "LimitError",
    "OptimizationError",
    "OptimizationResult",
    "SymbolicDifferentiationError",
    "adaptive_simpson",
    "as_expr",
    "cos",
    "derivative",
    "derivative_error_analysis",
    "derivative_with_error",
    "detect_discontinuity",
    "directional_derivative",
    "exp",
    "gaussian_quadrature",
    "gradient",
    "gradient_descent",
    "hessian",
    "improper_integral",
    "integrate",
    "is_continuous",
    "jacobian",
    "left_limit",
    "limit",
    "log",
    "nth_derivative",
    "partial_derivative",
    "riemann_sum",
    "right_limit",
    "second_derivative",
    "simpsons_rule",
    "sin",
    "sqrt",
    "symbolic_derivative",
    "tan",
    "trapezoidal_rule",
    "variable",
]
