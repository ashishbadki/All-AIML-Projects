"""Explicit ODE solvers supporting scalar equations and first-order systems."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

State: TypeAlias = float | tuple[float, ...]
RHS: TypeAlias = Callable[[float, State], State]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _state(value: State) -> tuple[tuple[float, ...], bool]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (_number(value, "initial value"),), True
    if not isinstance(value, Sequence) or not value:
        raise ValueError("initial value must be a finite scalar or non-empty sequence")
    return tuple(_number(item, "initial value") for item in value), False


def _restore(value: tuple[float, ...], scalar: bool) -> State:
    return value[0] if scalar else value


def _rhs(function: RHS, time: float, state: tuple[float, ...], scalar: bool) -> tuple[float, ...]:
    if not callable(function):
        raise TypeError("function must be callable")
    output = function(time, _restore(state, scalar))
    values, output_scalar = _state(output)
    if output_scalar != scalar or len(values) != len(state):
        raise ValueError("derivative must have the same shape as the state")
    return values


@dataclass(frozen=True, slots=True)
class ODESolution:
    """Trajectory returned by an ODE initial-value solver."""
    times: tuple[float, ...]
    values: tuple[State, ...]
    estimated_error: float | None = None


def _solve(function: RHS, initial_time: float, initial_value: State, final_time: float, step: float, method: str) -> ODESolution:
    start, end, step = _number(initial_time, "initial_time"), _number(final_time, "final_time"), _number(step, "step")
    if step <= 0.0:
        raise ValueError("step must be positive")
    state, scalar = _state(initial_value)
    direction = 1.0 if end >= start else -1.0
    times, values, current = [start], [_restore(state, scalar)], start
    while (end - current) * direction > 0.0:
        current_step = direction * min(step, abs(end - current))
        first = _rhs(function, current, state, scalar)
        if method == "euler":
            next_state = tuple(value + current_step * slope for value, slope in zip(state, first))
        elif method == "midpoint":
            middle = tuple(value + current_step * slope / 2.0 for value, slope in zip(state, first))
            middle_slope = _rhs(function, current + current_step / 2.0, middle, scalar)
            next_state = tuple(value + current_step * slope for value, slope in zip(state, middle_slope))
        elif method == "heun":
            prediction = tuple(value + current_step * slope for value, slope in zip(state, first))
            second = _rhs(function, current + current_step, prediction, scalar)
            next_state = tuple(value + current_step * (left + right) / 2.0 for value, left, right in zip(state, first, second))
        else:
            second_state = tuple(value + current_step * slope / 2.0 for value, slope in zip(state, first))
            second = _rhs(function, current + current_step / 2.0, second_state, scalar)
            third_state = tuple(value + current_step * slope / 2.0 for value, slope in zip(state, second))
            third = _rhs(function, current + current_step / 2.0, third_state, scalar)
            fourth_state = tuple(value + current_step * slope for value, slope in zip(state, third))
            fourth = _rhs(function, current + current_step, fourth_state, scalar)
            next_state = tuple(value + current_step * (one + 2.0 * two + 2.0 * three + four) / 6.0 for value, one, two, three, four in zip(state, first, second, third, fourth))
        current += current_step
        state = next_state
        times.append(current)
        values.append(_restore(state, scalar))
    return ODESolution(tuple(times), tuple(values))


def euler(function: RHS, initial_time: float, initial_value: State, final_time: float, step: float) -> ODESolution:
    """Solve an IVP by forward Euler's first-order method."""
    return _solve(function, initial_time, initial_value, final_time, step, "euler")


def improved_euler(function: RHS, initial_time: float, initial_value: State, final_time: float, step: float) -> ODESolution:
    """Solve an IVP by Heun's (improved Euler) second-order method."""
    return _solve(function, initial_time, initial_value, final_time, step, "heun")


def midpoint(function: RHS, initial_time: float, initial_value: State, final_time: float, step: float) -> ODESolution:
    """Solve an IVP by explicit midpoint's second-order method."""
    return _solve(function, initial_time, initial_value, final_time, step, "midpoint")


def runge_kutta4(function: RHS, initial_time: float, initial_value: State, final_time: float, step: float) -> ODESolution:
    """Solve an IVP using classical fourth-order Runge--Kutta."""
    return _solve(function, initial_time, initial_value, final_time, step, "rk4")


def adaptive_runge_kutta(function: RHS, initial_time: float, initial_value: State, final_time: float, *, initial_step: float = 0.1, tolerance: float = 1e-6, max_steps: int = 100_000) -> ODESolution:
    """Adapt RK4 step size using step-doubling local error estimates."""
    start, end, step, tolerance = _number(initial_time, "initial_time"), _number(final_time, "final_time"), _number(initial_step, "initial_step"), _number(tolerance, "tolerance")
    if step <= 0.0 or tolerance <= 0.0 or isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("initial_step, tolerance, and max_steps must be positive")
    state, scalar = _state(initial_value)
    direction, time, times, values, error = (1.0 if end >= start else -1.0), start, [start], [_restore(state, scalar)], 0.0
    for _ in range(max_steps):
        if (end - time) * direction <= 0.0:
            return ODESolution(tuple(times), tuple(values), error)
        signed_step = direction * min(step, abs(end - time))
        full = _solve(function, time, _restore(state, scalar), time + signed_step, abs(signed_step), "rk4").values[-1]
        half = _solve(function, time, _restore(state, scalar), time + signed_step / 2.0, abs(signed_step) / 2.0, "rk4").values[-1]
        two_half = _solve(function, time + signed_step / 2.0, half, time + signed_step, abs(signed_step) / 2.0, "rk4").values[-1]
        full_state, _ = _state(full)
        refined_state, _ = _state(two_half)
        estimate = max(abs(left - right) / 15.0 for left, right in zip(full_state, refined_state))
        if estimate <= tolerance:
            corrected = tuple(
                refined + (refined - coarse) / 15.0
                for coarse, refined in zip(full_state, refined_state)
            )
            time, state, error = time + signed_step, corrected, estimate
            times.append(time)
            values.append(_restore(state, scalar))
        step *= min(2.0, max(0.1, 0.9 * (tolerance / max(estimate, 1e-300)) ** 0.2))
    raise ArithmeticError("adaptive Runge-Kutta did not converge within max_steps")
