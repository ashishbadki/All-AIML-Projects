"""Tests for mathforge.statistics.probability."""
import math

import pytest

from mathforge.statistics.probability import (
    bayes_theorem,
    bernoulli_pmf,
    binomial_cdf,
    binomial_pmf,
    combinations,
    complement,
    conditional_probability,
    correlation,
    covariance,
    entropy,
    expected_value,
    exponential_cdf,
    exponential_pdf,
    factorial,
    geometric_pmf,
    independent_intersection,
    mean,
    median,
    mode,
    normal_cdf,
    normal_pdf,
    one_sample_z_test,
    percentile,
    permutations,
    poisson_pmf,
    quantile,
    sample_with_replacement,
    simple_random_sample,
    standard_deviation,
    standard_error,
    uniform_cdf,
    uniform_pdf,
    union_probability,
    variance,
    variance_from_distribution,
    z_confidence_interval,
    z_scores,
)

# Descriptive statistics

def test_mean_and_invalid_inputs():
    assert mean([1, 2, 3, 4, 5]) == 3.0
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(TypeError):
        mean([1, "2"])


def test_median_odd_and_even():
    assert median([5, 1, 3]) == 3.0
    assert median([1, 2, 3, 4]) == 2.5


def test_mode_returns_all_tied_modes():
    assert mode([1, 1, 2, 2, 3]) == (1.0, 2.0)


def test_quantile_and_percentile():
    assert quantile([1, 2, 3, 4], 0.25) == pytest.approx(1.75)
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)


@pytest.mark.parametrize("q", [-0.1, 1.1, math.inf, math.nan])
def test_quantile_rejects_invalid_q(q):
    with pytest.raises(ValueError):
        quantile([1, 2], q)


def test_population_and_sample_variance():
    assert variance([1, 2, 3, 4]) == pytest.approx(1.25)
    assert variance([1, 2, 3, 4], sample=True) == pytest.approx(5 / 3)
    assert standard_deviation([1, 2, 3, 4]) == pytest.approx(math.sqrt(1.25))


def test_sample_variance_requires_two_values():
    with pytest.raises(ValueError):
        variance([5], sample=True)


def test_covariance_population_and_sample():
    assert covariance([1, 2, 3], [2, 4, 6]) == pytest.approx(4 / 3)
    assert covariance([1, 2, 3], [2, 4, 6], sample=True) == pytest.approx(2)


def test_covariance_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        covariance([1, 2], [1])


def test_correlation_positive_and_negative():
    assert correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1)
    assert correlation([1, 2, 3], [6, 4, 2]) == pytest.approx(-1)


def test_correlation_rejects_constant_dataset():
    with pytest.raises(ValueError):
        correlation([1, 1, 1], [2, 3, 4])


def test_z_scores_are_standardized():
    result = z_scores([1, 2, 3])
    assert math.fsum(result) == pytest.approx(0.0, abs=1e-12)
    assert math.fsum(value * value for value in result) / 3 == pytest.approx(1.0)


def test_z_scores_reject_constant_data():
    with pytest.raises(ValueError):
        z_scores([7, 7, 7])


# Probability rules and counting

def test_complement_and_union():
    assert complement(0.3) == pytest.approx(0.7)
    assert union_probability(0.5, 0.4, 0.2) == pytest.approx(0.7)


def test_union_rejects_impossible_intersection():
    with pytest.raises(ValueError):
        union_probability(0.2, 0.3, 0.4)


def test_independent_intersection_and_conditional_probability():
    assert independent_intersection(0.5, 0.2) == pytest.approx(0.1)
    assert conditional_probability(0.2, 0.5) == pytest.approx(0.4)


def test_conditional_probability_rejects_zero_condition():
    with pytest.raises(ValueError):
        conditional_probability(0, 0)


def test_bayes_theorem():
    assert bayes_theorem(0.01, 0.9, 0.05) == pytest.approx(0.18)


def test_bayes_rejects_zero_evidence():
    with pytest.raises(ValueError):
        bayes_theorem(0.5, 0.5, 0)


def test_factorial_permutations_combinations():
    assert factorial(5) == 120
    assert permutations(5, 2) == 20
    assert permutations(5) == 120
    assert combinations(5, 2) == 10


def test_counting_rejects_invalid_values():
    with pytest.raises(ValueError):
        factorial(-1)
    with pytest.raises(TypeError):
        factorial(True)
    with pytest.raises(ValueError):
        combinations(2, 3)
    with pytest.raises(ValueError):
        permutations(2, 3)


# Discrete distributions

def test_bernoulli_pmf():
    assert bernoulli_pmf(1, 0.3) == pytest.approx(0.3)
    assert bernoulli_pmf(0, 0.3) == pytest.approx(0.7)
    assert bernoulli_pmf(2, 0.3) == 0.0


def test_binomial_pmf_and_cdf():
    assert binomial_pmf(2, 4, 0.5) == pytest.approx(0.375)
    assert binomial_cdf(2, 4, 0.5) == pytest.approx(0.6875)
    assert binomial_cdf(-1, 4, 0.5) == 0.0
    assert binomial_cdf(4, 4, 0.5) == 1.0


def test_geometric_pmf():
    assert geometric_pmf(1, 0.25) == pytest.approx(0.25)
    assert geometric_pmf(3, 0.25) == pytest.approx(0.140625)
    assert geometric_pmf(0, 0.25) == 0.0


def test_poisson_pmf_and_zero_rate():
    assert poisson_pmf(0, 0) == 1.0
    assert poisson_pmf(2, 0) == 0.0
    assert poisson_pmf(2, 3) == pytest.approx(0.2240418077)


def test_discrete_distributions_reject_invalid_parameters():
    with pytest.raises(ValueError):
        binomial_pmf(1, 3, 1.5)
    with pytest.raises(ValueError):
        poisson_pmf(1, -1)


# Continuous distributions

def test_uniform_pdf_and_cdf():
    assert uniform_pdf(2, 0, 4) == pytest.approx(0.25)
    assert uniform_pdf(5, 0, 4) == 0.0
    assert uniform_cdf(-1, 0, 4) == 0.0
    assert uniform_cdf(2, 0, 4) == pytest.approx(0.5)
    assert uniform_cdf(5, 0, 4) == 1.0


def test_uniform_rejects_invalid_interval():
    with pytest.raises(ValueError):
        uniform_pdf(1, 2, 2)


def test_normal_pdf_and_cdf():
    assert normal_pdf(0) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert normal_cdf(0) == pytest.approx(0.5)
    assert normal_cdf(1.96) == pytest.approx(0.975002, abs=1e-5)


def test_normal_rejects_nonpositive_sigma():
    with pytest.raises(ValueError):
        normal_pdf(0, sigma=0)


def test_exponential_pdf_and_cdf():
    assert exponential_pdf(0, rate=2) == pytest.approx(2)
    assert exponential_pdf(-1, rate=2) == 0.0
    assert exponential_cdf(0, rate=2) == 0.0
    assert exponential_cdf(1, rate=2) == pytest.approx(1 - math.exp(-2))


def test_exponential_rejects_nonpositive_rate():
    with pytest.raises(ValueError):
        exponential_cdf(1, rate=0)


# Discrete random-variable summaries

def test_expected_value_and_variance_from_distribution():
    outcomes, probabilities = [0, 1, 2], [0.25, 0.5, 0.25]
    assert expected_value(outcomes, probabilities) == pytest.approx(1)
    assert variance_from_distribution(outcomes, probabilities) == pytest.approx(0.5)


def test_distribution_summaries_validate_lengths_and_total():
    with pytest.raises(ValueError):
        expected_value([1, 2], [1.0])
    with pytest.raises(ValueError):
        expected_value([1, 2], [0.2, 0.2])


def test_entropy_in_bits_and_zero_probability():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert entropy([1.0, 0.0]) == pytest.approx(0.0)


def test_entropy_rejects_invalid_base():
    with pytest.raises(ValueError):
        entropy([0.5, 0.5], base=1.0)


@pytest.mark.parametrize("bad", [True, math.inf, math.nan, "3"])
def test_numeric_validation_rejects_bad_data(bad):
    with pytest.raises((TypeError, ValueError)):
        mean([1, bad])


# Sampling and normal-theory inference

def test_sampling_is_reproducible_and_without_replacement():
    population = [1, 2, 3, 4, 5]
    first = simple_random_sample(population, 3, seed=17)
    assert first == simple_random_sample(population, 3, seed=17)
    assert len(first) == 3
    assert len(set(first)) == 3
    assert set(first).issubset(population)


def test_sampling_with_replacement_is_reproducible():
    first = sample_with_replacement([1, 2], 10, seed=9)
    assert first == sample_with_replacement([1, 2], 10, seed=9)
    assert len(first) == 10
    assert set(first).issubset({1, 2})


def test_sampling_validates_size_and_population():
    with pytest.raises(ValueError):
        simple_random_sample([1, 2], 3)
    with pytest.raises(ValueError):
        sample_with_replacement([], 1)
    with pytest.raises(TypeError):
        simple_random_sample([1, 2], True)


def test_standard_error_known_and_estimated_population_std():
    assert standard_error([1, 2, 3, 4], population_std=2) == pytest.approx(1)
    assert standard_error([1, 2, 3, 4]) == pytest.approx(math.sqrt(5 / 3) / 2)


def test_z_confidence_interval_known_population_std():
    lower, upper = z_confidence_interval([10, 10, 10, 10], 2)
    assert lower == pytest.approx(8.040036, abs=1e-5)
    assert upper == pytest.approx(11.959964, abs=1e-5)


def test_z_confidence_interval_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        z_confidence_interval([1, 2], 0)
    with pytest.raises(ValueError):
        z_confidence_interval([1, 2], 1, confidence=1)


def test_one_sample_z_test_returns_statistic_and_two_sided_p_value():
    z_value, p_value = one_sample_z_test([11, 12, 13], 10, 2)
    assert z_value == pytest.approx(math.sqrt(3))
    assert 0.0 < p_value < 1.0


def test_one_sample_z_test_rejects_nonpositive_population_std():
    with pytest.raises(ValueError):
        one_sample_z_test([1, 2, 3], 2, 0)
