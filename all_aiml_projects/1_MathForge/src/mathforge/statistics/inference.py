"""Classical statistical inference with explicit assumptions and degrees of freedom."""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .probability import mean, standard_deviation, variance


def _data(values: Iterable[float], minimum: int = 2) -> tuple[float, ...]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError("values must be an iterable of real numbers") from exc
    if len(result) < minimum or any(not math.isfinite(value) for value in result):
        raise ValueError(f"at least {minimum} finite values are required")
    return result


def _probability(value: float, name: str = "confidence") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return float(value)


def _betacf(a: float, b: float, x: float) -> float:
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / max(d, tiny)
    result = d
    for iteration in range(1, 201):
        twice = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + twice) * (a + twice))
        d, c = 1.0 / max(1.0 + aa * d, tiny), max(1.0 + aa / c, tiny)
        result *= d * c
        aa = -(a + iteration) * (qab + iteration) * x / ((a + twice) * (qap + twice))
        d, c = 1.0 / max(1.0 + aa * d, tiny), max(1.0 + aa / c, tiny)
        change = d * c
        result *= change
        if abs(change - 1.0) < 3e-14:
            return result
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    return front * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(value: float, degrees_freedom: float) -> float:
    x = degrees_freedom / (degrees_freedom + value * value)
    tail = 0.5 * _regularized_beta(x, degrees_freedom / 2.0, 0.5)
    return 1.0 - tail if value >= 0.0 else tail


def _regularized_gamma(shape: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x < shape + 1.0:
        term = total = 1.0 / shape
        for iteration in range(1, 201):
            term *= x / (shape + iteration)
            total += term
            if abs(term) < abs(total) * 3e-14:
                return total * math.exp(-x + shape * math.log(x) - math.lgamma(shape))
    b, c, d = x + 1.0 - shape, 1e300, 1.0 / max(x + 1.0 - shape, 1e-300)
    fraction = d
    for iteration in range(1, 201):
        an = -iteration * (iteration - shape)
        b += 2.0
        d, c = 1.0 / max(an * d + b, 1e-300), max(b + an / c, 1e-300)
        delta = d * c
        fraction *= delta
        if abs(delta - 1.0) < 3e-14:
            return 1.0 - math.exp(-x + shape * math.log(x) - math.lgamma(shape)) * fraction
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


@dataclass(frozen=True, slots=True)
class TestResult:
    """Immutable result of a hypothesis test."""
    statistic: float
    p_value: float
    degrees_of_freedom: float | None


def confidence_interval(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float]:
    """Return a two-sided normal-approximation mean confidence interval.

    This interval assumes independent observations and an adequately large
    sample, or a known-normal population.
    """
    data, confidence = _data(values), _probability(confidence)
    critical = statistics_normal_inverse((1.0 + confidence) / 2.0)
    margin = critical * standard_deviation(data, sample=True) / math.sqrt(len(data))
    center = mean(data)
    return center - margin, center + margin


def statistics_normal_inverse(probability: float) -> float:
    """Approximate inverse standard normal CDF (Acklam's rational method)."""
    probability = _probability(probability, "probability")
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    if probability < 0.02425:
        q = math.sqrt(-2.0 * math.log(probability))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if probability > 0.97575:
        return -statistics_normal_inverse(1.0 - probability)
    q = probability - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def one_sample_t_test(values: Iterable[float], population_mean: float) -> TestResult:
    """Two-sided one-sample t-test, assuming independent normal observations."""
    data = _data(values)
    population_mean = float(population_mean)
    df = len(data) - 1
    statistic = (mean(data) - population_mean) / (standard_deviation(data, sample=True) / math.sqrt(len(data)))
    return TestResult(statistic, 2.0 * (1.0 - _student_t_cdf(abs(statistic), df)), df)


def independent_t_test(first: Iterable[float], second: Iterable[float], *, equal_variance: bool = False) -> TestResult:
    """Two-sided independent t-test; Welch's unequal-variance test by default."""
    first, second = _data(first), _data(second)
    first_variance, second_variance = variance(first, sample=True), variance(second, sample=True)
    if equal_variance:
        df: float = float(len(first) + len(second) - 2)
        pooled = ((len(first) - 1) * first_variance + (len(second) - 1) * second_variance) / df
        standard_error = math.sqrt(pooled * (1.0 / len(first) + 1.0 / len(second)))
    else:
        first_term, second_term = first_variance / len(first), second_variance / len(second)
        standard_error = math.sqrt(first_term + second_term)
        df = (first_term + second_term) ** 2 / (first_term**2 / (len(first) - 1) + second_term**2 / (len(second) - 1))
    statistic = (mean(first) - mean(second)) / standard_error
    return TestResult(statistic, 2.0 * (1.0 - _student_t_cdf(abs(statistic), df)), df)


def paired_t_test(first: Iterable[float], second: Iterable[float]) -> TestResult:
    """Two-sided t-test for paired observations."""
    first, second = _data(first), _data(second)
    if len(first) != len(second):
        raise ValueError("paired samples must have equal lengths")
    return one_sample_t_test((left - right for left, right in zip(first, second)), 0.0)


def chi_square_test(observed: Sequence[float], expected: Sequence[float]) -> TestResult:
    """Goodness-of-fit chi-square test; expected frequencies must all be positive."""
    if len(observed) < 2 or len(observed) != len(expected):
        raise ValueError("observed and expected must have equal lengths of at least two")
    observed, expected = _data(observed, 2), _data(expected, 2)
    if any(value <= 0.0 for value in expected):
        raise ValueError("expected frequencies must be positive")
    statistic = math.fsum((actual - anticipated) ** 2 / anticipated for actual, anticipated in zip(observed, expected))
    df = len(observed) - 1
    return TestResult(statistic, 1.0 - _regularized_gamma(df / 2.0, statistic / 2.0), float(df))


def one_way_anova(groups: Sequence[Iterable[float]]) -> TestResult:
    """One-way ANOVA under independent, normal, equal-variance assumptions."""
    samples = tuple(_data(group) for group in groups)
    if len(samples) < 2:
        raise ValueError("at least two groups are required")
    total_count = sum(len(group) for group in samples)
    grand = math.fsum(math.fsum(group) for group in samples) / total_count
    between = math.fsum(len(group) * (mean(group) - grand) ** 2 for group in samples)
    within = math.fsum(math.fsum((item - mean(group)) ** 2 for item in group) for group in samples)
    df_between, df_within = len(samples) - 1, total_count - len(samples)
    statistic = (between / df_between) / (within / df_within)
    # F CDF I_{d1*x/(d1*x+d2)}(d1/2,d2/2).
    cdf = _regularized_beta(df_between * statistic / (df_between * statistic + df_within), df_between / 2.0, df_within / 2.0)
    return TestResult(statistic, 1.0 - cdf, float(df_between))


def cohens_d(first: Iterable[float], second: Iterable[float]) -> float:
    """Return pooled-standard-deviation Cohen's d effect size."""
    first, second = _data(first), _data(second)
    pooled = math.sqrt(((len(first) - 1) * variance(first, sample=True) + (len(second) - 1) * variance(second, sample=True)) / (len(first) + len(second) - 2))
    if pooled == 0.0:
        raise ValueError("effect size is undefined for zero pooled variance")
    return (mean(first) - mean(second)) / pooled


def bootstrap_mean(values: Iterable[float], samples: int = 1000, *, seed: int | None = None) -> tuple[float, ...]:
    """Return bootstrap replicates of the sample mean."""
    data = _data(values)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    generator = random.Random(seed)
    return tuple(math.fsum(generator.choice(data) for _ in data) / len(data) for _ in range(samples))


def permutation_test(first: Iterable[float], second: Iterable[float], samples: int = 1000, *, seed: int | None = None) -> float:
    """Estimate a two-sided permutation p-value for difference in sample means."""
    first, second = _data(first), _data(second)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    observed = abs(mean(first) - mean(second))
    merged, generator, extreme = list(first + second), random.Random(seed), 0
    for _ in range(samples):
        generator.shuffle(merged)
        difference = abs(mean(merged[:len(first)]) - mean(merged[len(first):]))
        extreme += difference >= observed
    return (extreme + 1.0) / (samples + 1.0)
