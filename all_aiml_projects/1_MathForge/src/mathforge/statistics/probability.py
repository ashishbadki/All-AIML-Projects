"""Pure-Python statistics and probability functions for MathForge."""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from statistics import NormalDist

__all__ = [
    "bayes_theorem",
    "bernoulli_pmf",
    "binomial_cdf",
    "binomial_pmf",
    "combinations",
    "complement",
    "conditional_probability",
    "correlation",
    "covariance",
    "entropy",
    "expected_value",
    "exponential_cdf",
    "exponential_pdf",
    "factorial",
    "geometric_pmf",
    "independent_intersection",
    "mean",
    "median",
    "mode",
    "normal_cdf",
    "normal_pdf",
    "one_sample_z_test",
    "percentile",
    "permutations",
    "poisson_pmf",
    "quantile",
    "sample_with_replacement",
    "simple_random_sample",
    "standard_deviation",
    "standard_error",
    "uniform_cdf",
    "uniform_pdf",
    "union_probability",
    "variance",
    "variance_from_distribution",
    "z_confidence_interval",
    "z_scores",
]

_EPS = 1e-12


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number (not bool).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _data(values: Iterable[float], minimum: int = 1) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, Mapping)):
        raise TypeError("values must be a non-string iterable of real numbers.")
    try:
        result = tuple(_number(value, "each value") for value in values)
    except TypeError:
        raise
    except Exception as exc:
        raise TypeError("values must be an iterable of real numbers.") from exc
    if len(result) < minimum:
        raise ValueError(f"at least {minimum} value(s) are required.")
    return result


def _probability(value: float, name: str = "probability") -> float:
    result = _number(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return result


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _probability_vector(probabilities: Iterable[float]) -> tuple[float, ...]:
    values = _data(probabilities)
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("each probability must be between 0 and 1.")
    if not math.isclose(math.fsum(values), 1.0, rel_tol=_EPS, abs_tol=_EPS):
        raise ValueError("probabilities must sum to 1.")
    return values


# Descriptive statistics ----------------------------------------------------

def mean(values: Iterable[float]) -> float:
    """Arithmetic mean of a non-empty dataset."""
    data = _data(values)
    return math.fsum(data) / len(data)


def median(values: Iterable[float]) -> float:
    """Median of a non-empty dataset."""
    data = sorted(_data(values))
    middle = len(data) // 2
    if len(data) % 2:
        return data[middle]
    return data[middle - 1] / 2.0 + data[middle] / 2.0


def mode(values: Iterable[float]) -> tuple[float, ...]:
    """All most-frequent values, sorted ascending (may be multimodal)."""
    counts = Counter(_data(values))
    highest = max(counts.values())
    return tuple(sorted(value for value, count in counts.items() if count == highest))


def quantile(values: Iterable[float], q: float) -> float:
    """Quantile for q in [0, 1], using linear interpolation (Type 7)."""
    q_value = _number(q, "q")
    if not 0.0 <= q_value <= 1.0:
        raise ValueError("q must be between 0 and 1.")
    data = sorted(_data(values))
    position = (len(data) - 1) * q_value
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return data[low]
    fraction = position - low
    return data[low] * (1.0 - fraction) + data[high] * fraction


def percentile(values: Iterable[float], p: float) -> float:
    """Percentile for p in [0, 100]."""
    p_value = _number(p, "p")
    if not 0.0 <= p_value <= 100.0:
        raise ValueError("p must be between 0 and 100.")
    return quantile(values, p_value / 100.0)


def variance(values: Iterable[float], *, sample: bool = False) -> float:
    """Population variance by default; sample variance when sample=True."""
    if not isinstance(sample, bool):
        raise TypeError("sample must be a boolean.")
    data = _data(values, 2 if sample else 1)
    center = math.fsum(data) / len(data)
    total = math.fsum((item - center) ** 2 for item in data)
    return total / (len(data) - 1 if sample else len(data))


def standard_deviation(values: Iterable[float], *, sample: bool = False) -> float:
    """Population or sample standard deviation."""
    return math.sqrt(variance(values, sample=sample))


def covariance(x: Iterable[float], y: Iterable[float], *, sample: bool = False) -> float:
    """Population or sample covariance of paired observations."""
    if not isinstance(sample, bool):
        raise TypeError("sample must be a boolean.")
    x_data, y_data = _data(x, 2 if sample else 1), _data(y, 2 if sample else 1)
    if len(x_data) != len(y_data):
        raise ValueError("x and y must have equal lengths.")
    x_bar, y_bar = math.fsum(x_data) / len(x_data), math.fsum(y_data) / len(y_data)
    total = math.fsum((a - x_bar) * (b - y_bar) for a, b in zip(x_data, y_data))
    return total / (len(x_data) - 1 if sample else len(x_data))


def correlation(x: Iterable[float], y: Iterable[float]) -> float:
    """Pearson correlation coefficient; rejects constant datasets."""
    x_data, y_data = _data(x, 2), _data(y, 2)
    if len(x_data) != len(y_data):
        raise ValueError("x and y must have equal lengths.")
    x_bar, y_bar = math.fsum(x_data) / len(x_data), math.fsum(y_data) / len(y_data)
    dx = tuple(value - x_bar for value in x_data)
    dy = tuple(value - y_bar for value in y_data)
    xx, yy = math.fsum(v * v for v in dx), math.fsum(v * v for v in dy)
    if xx == 0.0 or yy == 0.0:
        raise ValueError("correlation is undefined for a constant dataset.")
    xy = math.fsum(a * b for a, b in zip(dx, dy))
    return max(-1.0, min(1.0, xy / math.sqrt(xx * yy)))


def z_scores(values: Iterable[float]) -> tuple[float, ...]:
    """Standardize values using the dataset's population mean and deviation."""
    data = _data(values)
    center = math.fsum(data) / len(data)
    spread = math.sqrt(math.fsum((v - center) ** 2 for v in data) / len(data))
    if spread == 0.0:
        raise ValueError("z-scores are undefined for a constant dataset.")
    return tuple((value - center) / spread for value in data)


# Probability rules and counting -------------------------------------------

def complement(probability: float) -> float:
    """P(not A) = 1 - P(A)."""
    return 1.0 - _probability(probability)


def union_probability(p_a: float, p_b: float, p_intersection: float = 0.0) -> float:
    """P(A union B) = P(A) + P(B) - P(A intersection B)."""
    a, b = _probability(p_a, "p_a"), _probability(p_b, "p_b")
    overlap = _probability(p_intersection, "p_intersection")
    if overlap > min(a, b):
        raise ValueError("intersection probability cannot exceed either event.")
    result = a + b - overlap
    if result > 1.0 + _EPS:
        raise ValueError("the supplied probabilities imply a union above 1.")
    return min(1.0, result)


def independent_intersection(p_a: float, p_b: float) -> float:
    """P(A intersection B) for independent events."""
    return _probability(p_a, "p_a") * _probability(p_b, "p_b")


def conditional_probability(p_a_and_b: float, p_b: float) -> float:
    """P(A|B) from the joint probability and P(B)."""
    joint, condition = _probability(p_a_and_b, "p_a_and_b"), _probability(p_b, "p_b")
    if condition == 0.0:
        raise ValueError("conditional probability is undefined when P(B)=0.")
    if joint > condition:
        raise ValueError("joint probability cannot exceed P(B).")
    return joint / condition


def bayes_theorem(prior: float, likelihood: float, evidence: float) -> float:
    """Posterior P(H|E) = P(E|H) * P(H) / P(E)."""
    prior_value = _probability(prior, "prior")
    likelihood_value = _probability(likelihood, "likelihood")
    evidence_value = _probability(evidence, "evidence")
    if evidence_value == 0.0:
        raise ValueError("evidence probability must be positive.")
    posterior = prior_value * likelihood_value / evidence_value
    if posterior > 1.0 + _EPS:
        raise ValueError("the supplied values produce an invalid posterior.")
    return min(1.0, posterior)


def factorial(n: int) -> int:
    """n! for a non-negative integer."""
    return math.factorial(_integer(n, "n"))


def permutations(n: int, r: int | None = None) -> int:
    """Ordered selections of r items from n; r defaults to n."""
    total = _integer(n, "n")
    selected = total if r is None else _integer(r, "r")
    if selected > total:
        raise ValueError("r cannot be greater than n.")
    return math.factorial(total) // math.factorial(total - selected)


def combinations(n: int, r: int) -> int:
    """Unordered selections of r items from n."""
    total, selected = _integer(n, "n"), _integer(r, "r")
    if selected > total:
        raise ValueError("r cannot be greater than n.")
    return math.comb(total, selected)


# Discrete distributions ----------------------------------------------------

def bernoulli_pmf(k: int, p: float) -> float:
    """Bernoulli PMF for k=0 or k=1; zero elsewhere."""
    probability = _probability(p, "p")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    return probability if k == 1 else (1.0 - probability if k == 0 else 0.0)


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Binomial PMF for X~Binomial(n,p)."""
    trials, probability = _integer(n, "n"), _probability(p, "p")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if not 0 <= k <= trials:
        return 0.0
    return math.comb(trials, k) * probability**k * (1.0 - probability)**(trials - k)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Binomial cumulative probability P(X<=k)."""
    trials, probability = _integer(n, "n"), _probability(p, "p")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k < 0:
        return 0.0
    if k >= trials:
        return 1.0
    return math.fsum(binomial_pmf(i, trials, probability) for i in range(k + 1))


def geometric_pmf(k: int, p: float) -> float:
    """Geometric PMF; k counts trials up to and including first success."""
    probability = _probability(p, "p")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    return 0.0 if k < 1 else (1.0 - probability) ** (k - 1) * probability


def poisson_pmf(k: int, rate: float) -> float:
    """Poisson PMF for a non-negative rate parameter."""
    parameter = _number(rate, "rate")
    if parameter < 0.0:
        raise ValueError("rate must be non-negative.")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k < 0:
        return 0.0
    if parameter == 0.0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-parameter + k * math.log(parameter) - math.lgamma(k + 1))


# Continuous distributions -------------------------------------------------

def uniform_pdf(x: float, lower: float, upper: float) -> float:
    """Uniform(lower, upper) probability density."""
    value, low, high = _number(x, "x"), _number(lower, "lower"), _number(upper, "upper")
    if high <= low:
        raise ValueError("upper must be greater than lower.")
    return 1.0 / (high - low) if low <= value <= high else 0.0


def uniform_cdf(x: float, lower: float, upper: float) -> float:
    """Uniform(lower, upper) cumulative distribution."""
    value, low, high = _number(x, "x"), _number(lower, "lower"), _number(upper, "upper")
    if high <= low:
        raise ValueError("upper must be greater than lower.")
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return (value - low) / (high - low)


def normal_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Normal(mu, sigma) probability density."""
    value, center, spread = _number(x, "x"), _number(mu, "mu"), _number(sigma, "sigma")
    if spread <= 0.0:
        raise ValueError("sigma must be positive.")
    z_value = (value - center) / spread
    if abs(z_value) > 38.0:
        return 0.0
    return math.exp(-0.5 * z_value * z_value) / (spread * math.sqrt(2.0 * math.pi))


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Normal(mu, sigma) cumulative distribution."""
    value, center, spread = _number(x, "x"), _number(mu, "mu"), _number(sigma, "sigma")
    if spread <= 0.0:
        raise ValueError("sigma must be positive.")
    return 0.5 * (1.0 + math.erf((value - center) / (spread * math.sqrt(2.0))))


def exponential_pdf(x: float, rate: float = 1.0) -> float:
    """Exponential density parameterized by positive rate (not scale)."""
    value, parameter = _number(x, "x"), _number(rate, "rate")
    if parameter <= 0.0:
        raise ValueError("rate must be positive.")
    return 0.0 if value < 0.0 else parameter * math.exp(-parameter * value)


def exponential_cdf(x: float, rate: float = 1.0) -> float:
    """Exponential cumulative distribution parameterized by positive rate."""
    value, parameter = _number(x, "x"), _number(rate, "rate")
    if parameter <= 0.0:
        raise ValueError("rate must be positive.")
    return 0.0 if value <= 0.0 else -math.expm1(-parameter * value)


# Discrete random-variable summaries ---------------------------------------

def expected_value(outcomes: Iterable[float], probabilities: Iterable[float]) -> float:
    """Expected value for aligned outcomes and probabilities summing to one."""
    values, weights = _data(outcomes), _probability_vector(probabilities)
    if len(values) != len(weights):
        raise ValueError("outcomes and probabilities must have equal lengths.")
    return math.fsum(value * weight for value, weight in zip(values, weights))


def variance_from_distribution(
    outcomes: Iterable[float], probabilities: Iterable[float]
) -> float:
    """Variance of a discrete random variable from its probability distribution."""
    values, weights = _data(outcomes), _probability_vector(probabilities)
    if len(values) != len(weights):
        raise ValueError("outcomes and probabilities must have equal lengths.")
    center = math.fsum(value * weight for value, weight in zip(values, weights))
    return math.fsum(weight * (value - center) ** 2 for value, weight in zip(values, weights))


def entropy(probabilities: Iterable[float], *, base: float = 2.0) -> float:
    """Shannon entropy; base=2 returns bits and base=e returns nats."""
    weights, logarithm_base = _probability_vector(probabilities), _number(base, "base")
    if logarithm_base <= 0.0 or logarithm_base == 1.0:
        raise ValueError("base must be positive and different from 1.")
    return -math.fsum(
        p * math.log(p, logarithm_base) for p in weights if p > 0.0
    )


# Sampling and normal-theory inference --------------------------------------

def _sample_size(value: int) -> int:
    return _integer(value, "sample_size")


def _seed_value(seed: int | None) -> int | None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None.")
    return seed


def simple_random_sample(
    population: Iterable[object], sample_size: int, *, seed: int | None = None
) -> tuple[object, ...]:
    """Draw a sample without replacement; optional seed makes it reproducible."""
    items = tuple(population)
    size = _sample_size(sample_size)
    if size > len(items):
        raise ValueError("sample_size cannot exceed population size without replacement.")
    return tuple(random.Random(_seed_value(seed)).sample(items, size))


def sample_with_replacement(
    population: Iterable[object], sample_size: int, *, seed: int | None = None
) -> tuple[object, ...]:
    """Draw a sample with replacement; optional seed makes it reproducible."""
    items = tuple(population)
    size = _sample_size(sample_size)
    if size and not items:
        raise ValueError("population cannot be empty when sample_size is positive.")
    generator = random.Random(_seed_value(seed))
    return tuple(generator.choices(items, k=size)) if size else ()


def standard_error(
    values: Iterable[float], *, population_std: float | None = None
) -> float:
    """Standard error of the mean.

    Supply population_std when the population standard deviation is known;
    otherwise the sample standard deviation (n-1 denominator) is used.
    """
    data = _data(values, 2 if population_std is None else 1)
    if population_std is None:
        spread = standard_deviation(data, sample=True)
    else:
        spread = _number(population_std, "population_std")
        if spread < 0.0:
            raise ValueError("population_std must be non-negative.")
    return spread / math.sqrt(len(data))


def z_confidence_interval(
    values: Iterable[float],
    population_std: float,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided z confidence interval for a mean with known population std.

    Returns (lower_bound, upper_bound). This is a z interval, not a t interval.
    """
    data = _data(values)
    spread = _number(population_std, "population_std")
    level = _number(confidence, "confidence")
    if spread <= 0.0:
        raise ValueError("population_std must be positive.")
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1.")
    critical = NormalDist().inv_cdf((1.0 + level) / 2.0)
    center = math.fsum(data) / len(data)
    margin = critical * spread / math.sqrt(len(data))
    return center - margin, center + margin


def one_sample_z_test(
    values: Iterable[float],
    hypothesized_mean: float,
    population_std: float,
) -> tuple[float, float]:
    """Two-sided one-sample z-test; returns (z_statistic, p_value).

    The population standard deviation must be known. For unknown population
    standard deviation, a one-sample t-test is the appropriate procedure.
    """
    data = _data(values)
    null_mean = _number(hypothesized_mean, "hypothesized_mean")
    spread = _number(population_std, "population_std")
    if spread <= 0.0:
        raise ValueError("population_std must be positive.")
    observed_mean = math.fsum(data) / len(data)
    z_value = (observed_mean - null_mean) / (spread / math.sqrt(len(data)))
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(z_value)))
    return z_value, max(0.0, min(1.0, p_value))
