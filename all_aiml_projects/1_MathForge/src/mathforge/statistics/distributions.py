"""Probability distributions and deterministic random sampling utilities."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .probability import (
    bernoulli_pmf,
    binomial_cdf,
    binomial_pmf,
    exponential_cdf,
    exponential_pdf,
    geometric_pmf,
    normal_cdf,
    normal_pdf,
    poisson_pmf,
    uniform_cdf,
    uniform_pdf,
)


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(value: object, name: str) -> float:
    value = _real(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def beta_pdf(x: float, alpha: float, beta: float) -> float:
    """Return the beta distribution density on ``[0, 1]``."""
    x, alpha, beta = _real(x, "x"), _positive(alpha, "alpha"), _positive(beta, "beta")
    if not 0.0 <= x <= 1.0:
        return 0.0
    if x == 0.0:
        return math.inf if alpha < 1.0 else 1.0 / math.exp(math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)) if alpha == 1.0 else 0.0
    if x == 1.0:
        return math.inf if beta < 1.0 else 1.0 / math.exp(math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)) if beta == 1.0 else 0.0
    return math.exp((alpha - 1.0) * math.log(x) + (beta - 1.0) * math.log1p(-x) - (math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)))


def gamma_pdf(x: float, shape: float, scale: float = 1.0) -> float:
    """Return the gamma density, parameterized by shape and scale."""
    x, shape, scale = _real(x, "x"), _positive(shape, "shape"), _positive(scale, "scale")
    if x < 0.0:
        return 0.0
    if x == 0.0:
        return math.inf if shape < 1.0 else 1.0 / scale if shape == 1.0 else 0.0
    return math.exp((shape - 1.0) * math.log(x) - x / scale - math.lgamma(shape) - shape * math.log(scale))


def _regularized_gamma(shape: float, value: float) -> float:
    """Evaluate the regularized lower incomplete gamma function by a series."""
    if value <= 0.0:
        return 0.0
    term = total = 1.0 / shape
    for index in range(1, 10_000):
        term *= value / (shape + index)
        total += term
        if abs(term) <= abs(total) * 1e-14:
            return total * math.exp(-value + shape * math.log(value) - math.lgamma(shape))
    raise ArithmeticError("gamma CDF series did not converge")


def gamma_cdf(x: float, shape: float, scale: float = 1.0) -> float:
    """Return the gamma CDF for moderate values using a convergent series."""
    x, shape, scale = _real(x, "x"), _positive(shape, "shape"), _positive(scale, "scale")
    if x <= 0.0:
        return 0.0
    # The complement form avoids cancellation and a slow series in the upper tail.
    if x / scale > shape + 1.0:
        from .inference import _regularized_gamma as _upper_regularized_gamma

        return _upper_regularized_gamma(shape, x / scale)
    return _regularized_gamma(shape, x / scale)


def beta_cdf(x: float, alpha: float, beta: float) -> float:
    """Return the beta CDF using a continued-fraction regularized beta function."""
    x, alpha, beta = _real(x, "x"), _positive(alpha, "alpha"), _positive(beta, "beta")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    from .inference import _regularized_beta

    return _regularized_beta(x, alpha, beta)


def poisson_cdf(k: int, rate: float) -> float:
    """Return ``P(X <= k)`` for a Poisson random variable."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    rate = _real(rate, "rate")
    if rate < 0.0:
        raise ValueError("rate must be non-negative")
    if k < 0:
        return 0.0
    if rate == 0.0:
        return 1.0
    term = math.exp(-rate)
    total = term
    for index in range(1, k + 1):
        term *= rate / index
        total += term
    return min(1.0, total)


def geometric_cdf(k: int, p: float) -> float:
    """Return the CDF of the one-indexed geometric distribution."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    p = _real(p, "p")
    if not 0.0 < p <= 1.0:
        raise ValueError("p must lie in (0, 1]")
    return 0.0 if k < 1 else 1.0 - (1.0 - p) ** k


def uniform_ppf(probability: float, lower: float = 0.0, upper: float = 1.0) -> float:
    """Return the uniform inverse CDF."""
    probability, lower, upper = _real(probability, "probability"), _real(lower, "lower"), _real(upper, "upper")
    if not 0.0 <= probability <= 1.0 or lower >= upper:
        raise ValueError("probability must be in [0, 1] and lower must be less than upper")
    return lower + probability * (upper - lower)


def exponential_ppf(probability: float, rate: float = 1.0) -> float:
    """Return the exponential inverse CDF; ``p=1`` maps to infinity."""
    probability, rate = _real(probability, "probability"), _positive(rate, "rate")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    return math.inf if probability == 1.0 else -math.log1p(-probability) / rate


def normal_ppf(probability: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Return normal inverse CDF for probabilities strictly inside ``(0, 1)``."""
    from .inference import statistics_normal_inverse

    return _real(mu, "mu") + _positive(sigma, "sigma") * statistics_normal_inverse(probability)


def multinomial_pmf(counts: Sequence[int], probabilities: Sequence[float]) -> float:
    """Return multinomial probability for non-negative integer counts."""
    if not isinstance(counts, Sequence) or not isinstance(probabilities, Sequence) or not counts or len(counts) != len(probabilities):
        raise ValueError("counts and probabilities must be equal non-empty sequences")
    checked_counts: list[int] = []
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("counts must be non-negative integers")
        checked_counts.append(count)
    checked_probabilities = [_real(value, "probability") for value in probabilities]
    if any(value < 0.0 or value > 1.0 for value in checked_probabilities) or not math.isclose(math.fsum(checked_probabilities), 1.0, abs_tol=1e-12):
        raise ValueError("probabilities must sum to one")
    total = sum(checked_counts)
    log_probability = math.lgamma(total + 1.0) - math.fsum(math.lgamma(count + 1.0) for count in checked_counts)
    for count, probability in zip(checked_counts, checked_probabilities):
        if probability == 0.0 and count:
            return 0.0
        if count:
            log_probability += count * math.log(probability)
    return math.exp(log_probability)


class RandomGenerator:
    """Isolated pseudo-random generator with deterministic optional seeding."""

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        self._random = random.Random(seed)

    def uniform(self, lower: float = 0.0, upper: float = 1.0) -> float:
        """Sample uniformly from the half-open interval ``[lower, upper)``."""
        lower, upper = _real(lower, "lower"), _real(upper, "upper")
        if lower >= upper:
            raise ValueError("lower must be less than upper")
        return self._random.uniform(lower, upper)

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Sample from a normal distribution."""
        return self._random.gauss(_real(mu, "mu"), _positive(sigma, "sigma"))

    def bernoulli(self, p: float) -> int:
        """Sample zero or one with probability ``p`` of one."""
        p = _real(p, "p")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must lie in [0, 1]")
        return int(self._random.random() < p)

    def binomial(self, n: int, p: float) -> int:
        """Sample a binomial variate by independent Bernoulli trials."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        return sum(self.bernoulli(p) for _ in range(n))

    def poisson(self, rate: float) -> int:
        """Sample a Poisson variate using Knuth's exact small-rate method."""
        rate = _real(rate, "rate")
        if rate < 0.0:
            raise ValueError("rate must be non-negative")
        if rate == 0.0:
            return 0
        if rate > 30.0:
            return max(0, round(self.normal(rate, math.sqrt(rate))))
        threshold, product, count = math.exp(-rate), 1.0, 0
        while product > threshold:
            count += 1
            product *= self._random.random()
        return count - 1


__all__ = [
    "RandomGenerator", "bernoulli_pmf", "beta_cdf", "beta_pdf", "binomial_cdf", "binomial_pmf",
    "exponential_cdf", "exponential_pdf", "exponential_ppf", "gamma_cdf", "gamma_pdf", "geometric_cdf", "geometric_pmf",
    "multinomial_pmf", "normal_cdf", "normal_pdf", "normal_ppf", "poisson_cdf", "poisson_pmf", "uniform_cdf", "uniform_pdf", "uniform_ppf",
]
