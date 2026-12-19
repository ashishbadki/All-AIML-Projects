"""Pure-Python discrete signal-processing primitives."""
from __future__ import annotations

import cmath
import math
from collections.abc import Sequence


def _signal(values: Sequence[complex | float], name: str = "signal") -> tuple[complex, ...]:
    if not isinstance(values, Sequence) or not values:
        raise ValueError(f"{name} must be a non-empty sequence")
    converted: list[complex] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
            raise TypeError(f"{name} values must be numeric")
        number = complex(value)
        if not math.isfinite(number.real) or not math.isfinite(number.imag):
            raise ValueError(f"{name} values must be finite")
        converted.append(number)
    return tuple(converted)


def dft(values: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return the O(n²) discrete Fourier transform of a finite signal."""
    data = _signal(values)
    size = len(data)
    return tuple(sum(value * cmath.exp(-2j * math.pi * index * sample / size) for sample, value in enumerate(data)) for index in range(size))


def idft(values: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return the inverse discrete Fourier transform."""
    data = _signal(values)
    size = len(data)
    return tuple(sum(value * cmath.exp(2j * math.pi * index * sample / size) for sample, value in enumerate(data)) / size for index in range(size))


def _fft(data: tuple[complex, ...], inverse: bool) -> tuple[complex, ...]:
    size = len(data)
    if size == 1:
        return data
    even, odd = _fft(data[::2], inverse), _fft(data[1::2], inverse)
    angle = (2.0 if inverse else -2.0) * math.pi / size
    factors = [cmath.exp(1j * angle * index) * odd[index] for index in range(size // 2)]
    return tuple(even[index] + factors[index] for index in range(size // 2)) + tuple(even[index] - factors[index] for index in range(size // 2))


def fft(values: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return a radix-2 Cooley--Tukey FFT; length must be a power of two."""
    data = _signal(values)
    if len(data) & (len(data) - 1):
        raise ValueError("FFT length must be a power of two")
    return _fft(data, False)


def ifft(values: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return the inverse radix-2 FFT; length must be a power of two."""
    data = _signal(values)
    if len(data) & (len(data) - 1):
        raise ValueError("FFT length must be a power of two")
    return tuple(value / len(data) for value in _fft(data, True))


def convolution(first: Sequence[complex | float], second: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return the linear discrete convolution of two signals."""
    first, second = _signal(first, "first"), _signal(second, "second")
    output = [0j] * (len(first) + len(second) - 1)
    for i, left in enumerate(first):
        for j, right in enumerate(second):
            output[i + j] += left * right
    return tuple(output)


def cross_correlation(first: Sequence[complex | float], second: Sequence[complex | float]) -> tuple[complex, ...]:
    """Return full cross-correlation, ordered from negative to positive lags."""
    first, second = _signal(first, "first"), _signal(second, "second")
    return convolution(first, tuple(value.conjugate() for value in reversed(second)))


def moving_average(values: Sequence[float], window: int) -> tuple[float, ...]:
    """Return valid-window moving averages."""
    data = _signal(values)
    if isinstance(window, bool) or not isinstance(window, int) or not 1 <= window <= len(data):
        raise ValueError("window must be an integer between 1 and the signal length")
    return tuple(sum(data[i:i + window]).real / window for i in range(len(data) - window + 1))


def low_pass_filter(values: Sequence[float], window: int) -> tuple[float, ...]:
    """Apply a causal boxcar low-pass filter, preserving signal length."""
    data = _signal(values)
    if isinstance(window, bool) or not isinstance(window, int) or not 1 <= window <= len(data):
        raise ValueError("window must be an integer between 1 and the signal length")
    return tuple(sum(data[max(0, i - window + 1):i + 1]).real / min(i + 1, window) for i in range(len(data)))


def high_pass_filter(values: Sequence[float], window: int) -> tuple[float, ...]:
    """Subtract the causal low-pass component from each sample."""
    data = _signal(values)
    low = low_pass_filter(values, window)
    return tuple(value.real - baseline for value, baseline in zip(data, low))


def smooth(values: Sequence[float], window: int = 3) -> tuple[float, ...]:
    """Smooth a signal using a centered moving average with edge truncation."""
    data = _signal(values)
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    radius = window // 2
    return tuple(sum(data[max(0, i - radius):min(len(data), i + radius + 1)]).real / (min(len(data), i + radius + 1) - max(0, i - radius)) for i in range(len(data)))
