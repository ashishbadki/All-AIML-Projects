
"""Tests for MathForge information theory operations."""

import math

import pytest

from mathforge.information_theory.information_theory import (
    conditional_entropy,
    conditional_mutual_information,
    cross_entropy,
    entropy,
    entropy_chain_rule,
    entropy_rate,
    information_gain,
    joint_entropy,
    js_divergence,
    kl_divergence,
    mutual_information,
    perplexity,
    self_information,
    variation_of_information,
)

# ============================================================
# 1. SELF INFORMATION
# ============================================================

def test_self_information() -> None:
    assert self_information(0.5) == pytest.approx(1.0)
    assert self_information(0.25) == pytest.approx(2.0)
    assert self_information(1.0) == pytest.approx(0.0)


def test_self_information_zero_probability() -> None:
    assert self_information(0.0) == math.inf


def test_self_information_custom_base() -> None:
    assert self_information(0.25, base=4) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, math.inf, math.nan],
)
def test_self_information_invalid_probability(
    probability: float,
) -> None:
    with pytest.raises(ValueError):
        self_information(probability)


# ============================================================
# 2. ENTROPY
# ============================================================

def test_entropy_fair_coin() -> None:
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)


def test_entropy_biased_coin() -> None:
    expected = (
        -0.25 * math.log2(0.25)
        -0.75 * math.log2(0.75)
    )

    assert entropy([0.25, 0.75]) == pytest.approx(expected)


def test_entropy_certain_event() -> None:
    assert entropy([1.0, 0.0]) == pytest.approx(0.0)


def test_entropy_uniform_distribution() -> None:
    assert entropy([0.25] * 4) == pytest.approx(2.0)


def test_entropy_custom_base() -> None:
    assert entropy([0.25, 0.75], base=2) == pytest.approx(
        entropy([0.25, 0.75])
    )


def test_entropy_rejects_empty_distribution() -> None:
    with pytest.raises(ValueError):
        entropy([])


@pytest.mark.parametrize(
    "distribution",
    [
        [0.2, 0.2],
        [-0.1, 1.1],
        [0.5, 0.6],
        [math.nan, 0.0],
        [math.inf, 0.0],
    ],
)
def test_entropy_invalid_distributions(
    distribution: list[float],
) -> None:
    with pytest.raises(ValueError):
        entropy(distribution)


def test_entropy_rejects_boolean_probability() -> None:
    with pytest.raises(TypeError):
        entropy([True, 0.0])


# ============================================================
# 3. JOINT AND CONDITIONAL ENTROPY
# ============================================================

def test_joint_entropy_independent_variables() -> None:
    joint = [
        [0.25, 0.25],
        [0.25, 0.25],
    ]

    assert joint_entropy(joint) == pytest.approx(2.0)


def test_joint_entropy_perfectly_correlated_variables() -> None:
    joint = [
        [0.5, 0.0],
        [0.0, 0.5],
    ]

    assert joint_entropy(joint) == pytest.approx(1.0)


def test_conditional_entropy_independent_variables() -> None:
    joint = [
        [0.25, 0.25],
        [0.25, 0.25],
    ]

    assert conditional_entropy(
        joint,
        target="x",
    ) == pytest.approx(1.0)

    assert conditional_entropy(
        joint,
        target="y",
    ) == pytest.approx(1.0)


def test_conditional_entropy_perfect_correlation() -> None:
    joint = [
        [0.5, 0.0],
        [0.0, 0.5],
    ]

    assert conditional_entropy(joint) == pytest.approx(0.0)


def test_conditional_entropy_invalid_target() -> None:
    with pytest.raises(ValueError):
        conditional_entropy(
            [[0.5, 0.0], [0.0, 0.5]],
            target="z",
        )


def test_entropy_chain_rule() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    assert entropy_chain_rule(joint) == pytest.approx(
        joint_entropy(joint)
    )


def test_joint_distribution_rejects_ragged_matrix() -> None:
    with pytest.raises(ValueError):
        joint_entropy([[0.5, 0.5], [1.0]])


# ============================================================
# 4. CROSS ENTROPY
# ============================================================

def test_cross_entropy_identical_distributions() -> None:
    p = [0.4, 0.6]

    assert cross_entropy(p, p) == pytest.approx(entropy(p))


def test_cross_entropy_different_distributions() -> None:
    result = cross_entropy(
        [0.5, 0.5],
        [0.9, 0.1],
    )

    assert result > 1.0


def test_cross_entropy_zero_predicted_probability() -> None:
    assert cross_entropy(
        [1.0, 0.0],
        [0.0, 1.0],
    ) == math.inf


def test_cross_entropy_zero_true_probability() -> None:
    assert cross_entropy(
        [1.0, 0.0],
        [0.5, 0.5],
    ) == pytest.approx(1.0)


def test_cross_entropy_rejects_different_lengths() -> None:
    with pytest.raises(ValueError):
        cross_entropy([0.5, 0.5], [1.0])


# ============================================================
# 5. KL DIVERGENCE
# ============================================================

def test_kl_divergence_identical_distributions() -> None:
    assert kl_divergence(
        [0.5, 0.5],
        [0.5, 0.5],
    ) == pytest.approx(0.0)


def test_kl_divergence_is_nonnegative() -> None:
    result = kl_divergence(
        [0.8, 0.2],
        [0.5, 0.5],
    )

    assert result >= 0.0


def test_kl_divergence_asymmetric() -> None:
    p = [0.8, 0.2]
    q = [0.5, 0.5]

    assert kl_divergence(p, q) != pytest.approx(
        kl_divergence(q, p)
    )


def test_kl_divergence_zero_reference_probability() -> None:
    assert kl_divergence(
        [1.0, 0.0],
        [0.0, 1.0],
    ) == math.inf


def test_kl_divergence_custom_base() -> None:
    p = [0.8, 0.2]
    q = [0.5, 0.5]

    assert kl_divergence(p, q, base=math.e) == pytest.approx(
        kl_divergence(p, q) * math.log(2)
    )


# ============================================================
# 6. JENSEN-SHANNON DIVERGENCE
# ============================================================

def test_js_divergence_identical_distributions() -> None:
    p = [0.5, 0.5]

    assert js_divergence(p, p) == pytest.approx(0.0)


def test_js_divergence_symmetric() -> None:
    p = [0.8, 0.2]
    q = [0.3, 0.7]

    assert js_divergence(p, q) == pytest.approx(
        js_divergence(q, p)
    )


def test_js_divergence_opposite_distributions() -> None:
    result = js_divergence(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert result == pytest.approx(1.0)


def test_js_divergence_is_bounded() -> None:
    result = js_divergence(
        [0.8, 0.2],
        [0.3, 0.7],
    )

    assert 0.0 <= result <= 1.0


# ============================================================
# 7. MUTUAL INFORMATION
# ============================================================

def test_mutual_information_independent_variables() -> None:
    joint = [
        [0.25, 0.25],
        [0.25, 0.25],
    ]

    assert mutual_information(joint) == pytest.approx(0.0)


def test_mutual_information_perfect_correlation() -> None:
    joint = [
        [0.5, 0.0],
        [0.0, 0.5],
    ]

    assert mutual_information(joint) == pytest.approx(1.0)


def test_mutual_information_unequal_marginals() -> None:
    joint = [
        [0.4, 0.1],
        [0.1, 0.4],
    ]

    assert mutual_information(joint) > 0.0


def test_mutual_information_entropy_identity() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    expected = (
        entropy([0.3, 0.7])
        + entropy([0.4, 0.6])
        - joint_entropy(joint)
    )

    assert mutual_information(joint) == pytest.approx(expected)


# ============================================================
# 8. CONDITIONAL MUTUAL INFORMATION
# ============================================================

def test_conditional_mutual_information_independent_variables() -> None:
    tensor = [
        [[0.25, 0.25]],
        [[0.25, 0.25]],
    ]

    assert conditional_mutual_information(tensor) == pytest.approx(0.0)


def test_conditional_mutual_information_perfect_dependence() -> None:
    tensor = [
        [[0.5, 0.0]],
        [[0.0, 0.5]],
    ]

    assert conditional_mutual_information(tensor) == pytest.approx(1.0)


def test_conditional_mutual_information_custom_base() -> None:
    tensor = [
        [[0.5, 0.0]],
        [[0.0, 0.5]],
    ]

    assert conditional_mutual_information(
        tensor,
        base=4,
    ) == pytest.approx(0.5)


def test_conditional_mutual_information_rejects_ragged_tensor() -> None:
    with pytest.raises(ValueError):
        conditional_mutual_information(
            [[[0.5], [0.5]], [[1.0]]]
        )


# ============================================================
# 9. INFORMATION GAIN
# ============================================================

def test_information_gain_perfect_split() -> None:
    parent = [0, 0, 1, 1]
    children = [[0, 0], [1, 1]]

    assert information_gain(parent, children) == pytest.approx(1.0)


def test_information_gain_no_improvement() -> None:
    parent = [0, 0, 1, 1]
    children = [[0, 1], [0, 1]]

    assert information_gain(parent, children) == pytest.approx(0.0)


def test_information_gain_unequal_split() -> None:
    parent = [0, 0, 0, 1]
    children = [[0, 0], [0, 1]]

    result = information_gain(parent, children)

    assert 0.0 < result < 1.0


def test_information_gain_rejects_invalid_partition() -> None:
    with pytest.raises(ValueError):
        information_gain(
            [0, 0, 1, 1],
            [[0, 0], [1]],
        )


def test_information_gain_rejects_empty_parent() -> None:
    with pytest.raises(ValueError):
        information_gain([], [[0]])


def test_information_gain_rejects_empty_child() -> None:
    with pytest.raises(ValueError):
        information_gain([0, 1], [[0], []])


# ============================================================
# 10. VARIATION OF INFORMATION
# ============================================================

def test_variation_of_information_identical_variables() -> None:
    joint = [
        [0.5, 0.0],
        [0.0, 0.5],
    ]

    assert variation_of_information(joint) == pytest.approx(0.0)


def test_variation_of_information_independent_variables() -> None:
    joint = [
        [0.25, 0.25],
        [0.25, 0.25],
    ]

    assert variation_of_information(joint) == pytest.approx(2.0)


def test_variation_of_information_is_symmetric() -> None:
    joint = [
        [0.4, 0.1],
        [0.2, 0.3],
    ]

    transposed = [
        [0.4, 0.2],
        [0.1, 0.3],
    ]

    assert variation_of_information(joint) == pytest.approx(
        variation_of_information(transposed)
    )


# ============================================================
# 11. ENTROPY RATE
# ============================================================

def test_entropy_rate_deterministic_chain() -> None:
    transition = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    stationary = [0.5, 0.5]

    assert entropy_rate(
        transition,
        stationary,
    ) == pytest.approx(0.0)


def test_entropy_rate_fair_transition_matrix() -> None:
    transition = [
        [0.5, 0.5],
        [0.5, 0.5],
    ]

    stationary = [0.5, 0.5]

    assert entropy_rate(
        transition,
        stationary,
    ) == pytest.approx(1.0)


def test_entropy_rate_nonuniform_stationary_distribution() -> None:
    transition = [
        [0.9, 0.1],
        [0.5, 0.5],
    ]

    stationary = [5.0 / 6.0, 1.0 / 6.0]

    expected = (
        (5.0 / 6.0) * entropy([0.9, 0.1])
        + (1.0 / 6.0) * entropy([0.5, 0.5])
    )

    assert entropy_rate(
        transition,
        stationary,
    ) == pytest.approx(expected)


def test_entropy_rate_computes_stationary_distribution() -> None:
    transition = [
        [0.9, 0.1],
        [0.5, 0.5],
    ]

    result = entropy_rate(transition)

    assert result > 0.0


def test_entropy_rate_rejects_non_square_matrix() -> None:
    with pytest.raises(ValueError):
        entropy_rate([[0.5, 0.5]])


def test_entropy_rate_rejects_invalid_row_sum() -> None:
    with pytest.raises(ValueError):
        entropy_rate([[0.5, 0.2], [0.5, 0.5]])


def test_entropy_rate_rejects_invalid_stationary_distribution() -> None:
    with pytest.raises(ValueError):
        entropy_rate(
            [[0.9, 0.1], [0.5, 0.5]],
            [0.5, 0.5],
        )


# ============================================================
# 12. PERPLEXITY
# ============================================================

def test_perplexity_single_event() -> None:
    assert perplexity([0.5]) == pytest.approx(2.0)


def test_perplexity_multiple_events() -> None:
    probabilities = [0.5, 0.5, 0.5, 0.5]

    assert perplexity(probabilities) == pytest.approx(2.0)


def test_perplexity_different_probabilities() -> None:
    result = perplexity([0.5, 0.25])

    assert result == pytest.approx(math.sqrt(8.0))


def test_perplexity_zero_probability() -> None:
    assert perplexity([0.5, 0.0]) == math.inf


def test_perplexity_probability_one() -> None:
    assert perplexity([1.0, 1.0]) == pytest.approx(1.0)


def test_perplexity_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        perplexity([])


def test_perplexity_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        perplexity([0.5, 1.5])


# ============================================================
# 13. LOGARITHM BASE VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "base",
    [0.0, 1.0, -2.0, math.inf, math.nan],
)
def test_invalid_logarithm_base(base: float) -> None:
    with pytest.raises(ValueError):
        entropy([0.5, 0.5], base=base)


def test_boolean_base_is_rejected() -> None:
    with pytest.raises(TypeError):
        entropy([0.5, 0.5], base=True)


# ============================================================
# 14. MATHEMATICAL IDENTITIES
# ============================================================

def test_entropy_is_nonnegative() -> None:
    assert entropy([0.2, 0.3, 0.5]) >= 0.0


def test_joint_entropy_is_at_least_marginal_entropy() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    assert joint_entropy(joint) >= entropy([0.3, 0.7]) - 1e-10


def test_conditional_entropy_is_nonnegative() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    assert conditional_entropy(joint) >= 0.0


def test_mutual_information_is_nonnegative() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    assert mutual_information(joint) >= 0.0


def test_cross_entropy_equals_entropy_plus_kl() -> None:
    p = [0.8, 0.2]
    q = [0.5, 0.5]

    assert cross_entropy(p, q) == pytest.approx(
        entropy(p) + kl_divergence(p, q)
    )


def test_mutual_information_equals_entropy_difference() -> None:
    joint = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    expected = (
        entropy([0.3, 0.7])
        - conditional_entropy(joint)
    )

    assert mutual_information(joint) == pytest.approx(expected)
