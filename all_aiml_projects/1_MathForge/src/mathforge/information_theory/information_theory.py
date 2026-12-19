
"""Information theory operations implemented using pure Python.

The module provides entropy, information measures, divergence,
mutual information, information gain, entropy rate, and perplexity.

No NumPy, SciPy, or Scikit-learn dependencies are used.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)

DEFAULT_BASE = 2.0
DEFAULT_TOLERANCE = 1e-9


# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def _validate_base(base: float) -> float:
    """Validate and return a logarithm base."""
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise TypeError("Logarithm base must be a real number.")

    base = float(base)

    if not math.isfinite(base) or base <= 0.0 or base == 1.0:
        raise ValueError("Base must be finite, positive, and different from 1.")

    return base


def _validate_probability(
    probability: float,
    *,
    name: str = "Probability",
) -> float:
    """Validate one probability value."""
    if isinstance(probability, bool) or not isinstance(
        probability, (int, float)
    ):
        raise TypeError(f"{name} must be a real number.")

    probability = float(probability)

    if not math.isfinite(probability):
        raise ValueError(f"{name} must be finite.")

    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return probability


def _validate_distribution(
    probabilities: Sequence[float],
    *,
    name: str = "Probability distribution",
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[float, ...]:
    """Validate a normalized probability distribution."""
    if isinstance(probabilities, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers.")

    values = tuple(
    _validate_probability(value, name=f"{name} element")
    for value in probabilities
)

    if not values:
        raise ValueError(f"{name} cannot be empty.")

    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Tolerance must be finite and non-negative.")

    total = math.fsum(values)

    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(
            f"{name} must sum to 1.0; received {total!r}."
        )

    return values


def _validate_joint_distribution(
    joint_distribution: Sequence[Sequence[float]],
    *,
    name: str = "Joint distribution",
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[tuple[float, ...], ...]:
    """Validate a two-dimensional joint probability distribution."""
    if isinstance(joint_distribution, (str, bytes)):
        raise TypeError(f"{name} must be a two-dimensional sequence.")

    try:
        rows = tuple(
            tuple(row) for row in joint_distribution
        )
    except TypeError as exc:
        raise TypeError(
            f"{name} must be a two-dimensional sequence."
        ) from exc

    if not rows or not rows[0]:
        raise ValueError(f"{name} cannot be empty.")

    columns = len(rows[0])

    if any(len(row) != columns for row in rows):
        raise ValueError(f"{name} must be rectangular.")

    flat = _validate_distribution(
        tuple(value for row in rows for value in row),
        name=name,
        tolerance=tolerance,
    )

    return tuple(
        flat[index:index + columns]
        for index in range(0, len(flat), columns)
    )


def _validate_joint_tensor(
    tensor: Sequence[Sequence[Sequence[float]]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Validate a three-dimensional joint distribution.

    Axis order: X, Y, Z.
    """
    if isinstance(tensor, (str, bytes)):
        raise TypeError("Joint tensor must be three-dimensional.")

    try:
        layers = tuple(
            tuple(tuple(row) for row in layer)
            for layer in tensor
        )
    except TypeError as exc:
        raise TypeError(
            "Joint tensor must be three-dimensional."
        ) from exc

    if not layers or not layers[0] or not layers[0][0]:
        raise ValueError("Joint tensor cannot be empty.")

    y_size = len(layers[0])
    z_size = len(layers[0][0])

    if any(
        len(layer) != y_size
        or any(len(row) != z_size for row in layer)
        for layer in layers
    ):
        raise ValueError("Joint tensor must have consistent dimensions.")

    flat = _validate_distribution(
        tuple(
            value
            for layer in layers
            for row in layer
            for value in row
        ),
        name="Joint tensor",
        tolerance=tolerance,
    )

    result = []
    index = 0

    for _ in layers:
        layer = []

        for _ in range(y_size):
            layer.append(tuple(flat[index:index + z_size]))
            index += z_size

        result.append(tuple(layer))

    return tuple(result)


def _logarithm(value: float, base: float) -> float:
    """Calculate a logarithm using the change-of-base formula."""
    return math.log(value) / math.log(base)


def _clean_nonnegative(value: float) -> float:
    """Remove insignificant negative floating-point errors."""
    if value < 0.0 and value >= -1e-12:
        return 0.0

    if value < 0.0:
        raise ArithmeticError(
            f"Unexpected negative information measure: {value}."
        )

    return value


def _marginal_x(
    joint: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    """Calculate the marginal distribution of X (rows)."""
    return tuple(math.fsum(row) for row in joint)


def _marginal_y(
    joint: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    """Calculate the marginal distribution of Y (columns)."""
    return tuple(
        math.fsum(row[column] for row in joint)
        for column in range(len(joint[0]))
    )


# ============================================================
# 2. INFORMATION FUNDAMENTALS
# ============================================================

def self_information(
    probability: float,
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate self-information: I(x) = -log_base(P(x)).

    A zero-probability event has infinite self-information.
    """
    probability = _validate_probability(probability)
    base = _validate_base(base)

    if probability == 0.0:
        return math.inf

    return -_logarithm(probability, base)


def entropy(
    probabilities: Sequence[float],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate Shannon entropy of a probability distribution."""
    values = _validate_distribution(probabilities)
    base = _validate_base(base)

    return math.fsum(
        -p * _logarithm(p, base)
        for p in values
        if p > 0.0
    )


def joint_entropy(
    joint_distribution: Sequence[Sequence[float]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate joint entropy H(X, Y).

    Rows represent X and columns represent Y.
    """
    joint = _validate_joint_distribution(joint_distribution)
    base = _validate_base(base)

    return math.fsum(
        -p * _logarithm(p, base)
        for row in joint
        for p in row
        if p > 0.0
    )



def conditional_entropy(
    joint_distribution: Sequence[Sequence[float]],
    *,
    target: str = "x",
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate conditional entropy.

    target='x': H(X | Y)
    target='y': H(Y | X)

    Rows represent X and columns represent Y.
    """
    joint = _validate_joint_distribution(joint_distribution)
    base = _validate_base(base)

    if target not in ("x", "y"):
        raise ValueError("Target must be either 'x' or 'y'.")

    marginal_x = _marginal_x(joint)
    marginal_y = _marginal_y(joint)

    conditional = []

    for i, row in enumerate(joint):
        for j, probability in enumerate(row):
            if probability == 0.0:
                continue

            if target == "x":
                # H(X | Y): denominator uses P(Y=j).
                marginal = marginal_y[j]
            else:
                # H(Y | X): denominator uses P(X=i).
                marginal = marginal_x[i]

            conditional.append(
                probability * _logarithm(
                    marginal / probability,
                    base,
                )
            )

    return _clean_nonnegative(math.fsum(conditional))


def entropy_chain_rule(
    joint_distribution: Sequence[Sequence[float]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate H(X) + H(Y | X), using the entropy chain rule."""
    joint = _validate_joint_distribution(joint_distribution)

    return (
        entropy(_marginal_x(joint), base)
        + conditional_entropy(
            joint,
            target="y",
            base=base,
        )
    )


# ============================================================
# 3. INFORMATION MEASURES
# ============================================================

def cross_entropy(
    true_distribution: Sequence[float],
    predicted_distribution: Sequence[float],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate cross-entropy H(P, Q).

    Returns infinity if Q assigns zero probability to an event
    that has positive probability under P.
    """
    p = _validate_distribution(
        true_distribution,
        name="True distribution",
    )
    q = _validate_distribution(
        predicted_distribution,
        name="Predicted distribution",
    )
    base = _validate_base(base)

    if len(p) != len(q):
        raise ValueError("Distributions must have equal lengths.")

    terms = []

    for true_probability, predicted_probability in zip(p, q):
        if true_probability == 0.0:
            continue

        if predicted_probability == 0.0:
            return math.inf

        terms.append(
            -true_probability * _logarithm(predicted_probability, base)
        )

    return math.fsum(terms)


def kl_divergence(
    true_distribution: Sequence[float],
    reference_distribution: Sequence[float],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate Kullback-Leibler divergence D_KL(P || Q)."""
    p = _validate_distribution(
        true_distribution,
        name="True distribution",
    )
    q = _validate_distribution(
        reference_distribution,
        name="Reference distribution",
    )
    base = _validate_base(base)

    if len(p) != len(q):
        raise ValueError("Distributions must have equal lengths.")

    terms = []

    for p_value, q_value in zip(p, q):
        if p_value == 0.0:
            continue

        if q_value == 0.0:
            return math.inf

        terms.append(
            p_value * _logarithm(p_value / q_value, base)
        )

    return _clean_nonnegative(math.fsum(terms))


def js_divergence(
    first_distribution: Sequence[float],
    second_distribution: Sequence[float],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate Jensen-Shannon divergence."""
    p = _validate_distribution(
        first_distribution,
        name="First distribution",
    )
    q = _validate_distribution(
        second_distribution,
        name="Second distribution",
    )
    base = _validate_base(base)

    if len(p) != len(q):
        raise ValueError("Distributions must have equal lengths.")

    midpoint = tuple(
        (p_value + q_value) / 2.0
        for p_value, q_value in zip(p, q)
    )

    result = (
        0.5 * kl_divergence(p, midpoint, base)
        + 0.5 * kl_divergence(q, midpoint, base)
    )

    return _clean_nonnegative(result)


# ============================================================
# 4. MUTUAL INFORMATION
# ============================================================

def mutual_information(
    joint_distribution: Sequence[Sequence[float]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate mutual information I(X; Y)."""
    joint = _validate_joint_distribution(joint_distribution)
    base = _validate_base(base)

    marginal_x = _marginal_x(joint)
    marginal_y = _marginal_y(joint)

    terms = []

    for i, row in enumerate(joint):
        for j, probability in enumerate(row):
            if probability == 0.0:
                continue

            independent_probability = marginal_x[i] * marginal_y[j]

            terms.append(
                probability
                * _logarithm(
                    probability / independent_probability,
                    base,
                )
            )

    return _clean_nonnegative(math.fsum(terms))


def conditional_mutual_information(
    joint_tensor: Sequence[Sequence[Sequence[float]]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate I(X; Z | Y) from a joint P(X, Y, Z).

    Tensor axes are ordered X, Y, Z.
    """
    tensor = _validate_joint_tensor(joint_tensor)
    base = _validate_base(base)

    # P(X, Y)
    xy = tuple(
        tuple(math.fsum(row) for row in layer)
        for layer in tensor
    )

    # P(Y, Z)
    yz = tuple(
        tuple(
            math.fsum(
                tensor[x][y][z]
                for x in range(len(tensor))
            )
            for z in range(len(tensor[0][0]))
        )
        for y in range(len(tensor[0]))
    )

    # P(Y)
    py = tuple(
        math.fsum(row)
        for row in yz
    )

    # I(X; Z | Y) = sum P(x,y,z) log(P(x,y,z)P(y) /
    #                                      (P(x,y)P(y,z)))
    terms = []

    for x in range(len(tensor)):
        for y in range(len(tensor[0])):
            for z in range(len(tensor[0][0])):
                probability = tensor[x][y][z]

                if probability == 0.0:
                    continue

                denominator = xy[x][y] * yz[y][z]
                numerator = probability * py[y]

                terms.append(
                    probability
                    * _logarithm(numerator / denominator, base)
                )

    return _clean_nonnegative(math.fsum(terms))


# ============================================================
# 5. ADVANCED INFORMATION THEORY
# ============================================================

def information_gain(
    parent_labels: Sequence[T],
    child_groups: Sequence[Sequence[T]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate information gain after splitting a dataset.

    The child groups must partition the parent labels exactly.
    """
    if isinstance(parent_labels, (str, bytes)):
        raise TypeError("Parent labels must be a sequence.")

    if isinstance(child_groups, (str, bytes)):
        raise TypeError("Child groups must be a sequence of groups.")

    parent = tuple(parent_labels)
    children = tuple(tuple(group) for group in child_groups)

    if not parent:
        raise ValueError("Parent labels cannot be empty.")

    if not children:
        raise ValueError("At least one child group is required.")

    if any(not group for group in children):
        raise ValueError("Child groups cannot be empty.")

    try:
        parent_counts = Counter(parent)
        child_counts = Counter(
            label
            for group in children
            for label in group
        )
    except TypeError as exc:
        raise TypeError("Labels must be hashable.") from exc

    if parent_counts != child_counts:
        raise ValueError(
            "Child groups must partition parent labels exactly."
        )

    base = _validate_base(base)

    parent_distribution = tuple(
        count / len(parent)
        for count in parent_counts.values()
    )

    parent_entropy = entropy(parent_distribution, base)

    weighted_child_entropy = math.fsum(
        (len(group) / len(parent))
        * entropy(
            tuple(
                count / len(group)
                for count in Counter(group).values()
            ),
            base,
        )
        for group in children
    )

    return _clean_nonnegative(
        parent_entropy - weighted_child_entropy
    )


def variation_of_information(
    joint_distribution: Sequence[Sequence[float]],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate variation of information.

    VI(X, Y) = H(X | Y) + H(Y | X).
    """
    joint = _validate_joint_distribution(joint_distribution)

    result = (
        conditional_entropy(joint, target="x", base=base)
        + conditional_entropy(joint, target="y", base=base)
    )

    return _clean_nonnegative(result)


def _stationary_distribution(
    transition_matrix: tuple[tuple[float, ...], ...],
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[float, ...]:
    """Estimate a stationary distribution using power iteration.

    This method requires the iteration to converge.
    """
    size = len(transition_matrix)
    distribution = tuple(1.0 / size for _ in range(size))

    for _ in range(max_iterations):
        next_distribution = tuple(
            math.fsum(
                distribution[i] * transition_matrix[i][j]
                for i in range(size)
            )
            for j in range(size)
        )

        difference = max(
            abs(next_distribution[i] - distribution[i])
            for i in range(size)
        )

        distribution = next_distribution

        if difference <= tolerance:
            return distribution

    raise ValueError(
        "Stationary distribution did not converge. "
        "Supply a stationary_distribution explicitly."
    )



def entropy_rate(
    transition_matrix: Sequence[Sequence[float]],
    stationary_distribution: Sequence[float] | None = None,
    base: float = DEFAULT_BASE,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = 100_000,
) -> float:
    """Calculate the entropy rate of a finite-state Markov chain.

    H_rate = sum_i pi_i * H(P(X_t | X_(t-1) = i))

    Rows represent current states.
    Columns represent next states.

    Each transition matrix row must sum to 1.
    """
    if isinstance(transition_matrix, (str, bytes)):
        raise TypeError(
            "Transition matrix must be a two-dimensional sequence."
        )

    try:
        matrix = tuple(
            tuple(
                _validate_probability(
                    value,
                    name="Transition probability",
                )
                for value in row
            )
            for row in transition_matrix
        )
    except TypeError as exc:
        raise TypeError(
            "Transition matrix must be a two-dimensional sequence."
        ) from exc

    if not matrix or not matrix[0]:
        raise ValueError("Transition matrix cannot be empty.")

    size = len(matrix)

    if any(len(row) != size for row in matrix):
        raise ValueError("Transition matrix must be square.")

    base = _validate_base(base)

    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(
            "Tolerance must be finite and positive."
        )

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations <= 0
    ):
        raise ValueError(
            "max_iterations must be a positive integer."
        )

    # Validate every row independently.
    for row in matrix:
        if not math.isclose(
            math.fsum(row),
            1.0,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise ValueError(
                "Every transition matrix row must sum to 1."
            )

    # Calculate or validate stationary distribution.
    if stationary_distribution is None:
        stationary = _stationary_distribution(
            matrix,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
    else:
        stationary = _validate_distribution(
            stationary_distribution,
            name="Stationary distribution",
            tolerance=tolerance,
        )

        if len(stationary) != size:
            raise ValueError(
                "Stationary distribution size must match matrix size."
            )

    # Verify the stationary condition: pi * P = pi.
    for j in range(size):
        expected = math.fsum(
            stationary[i] * matrix[i][j]
            for i in range(size)
        )

        if not math.isclose(
            expected,
            stationary[j],
            rel_tol=0.0,
            abs_tol=tolerance * 10.0,
        ):
            raise ValueError(
                "Provided distribution is not stationary for "
                "the transition matrix."
            )

    # Weighted average of transition-row entropies.
    return math.fsum(
        stationary[i] * entropy(matrix[i], base)
        for i in range(size)
    )


# ============================================================
# 6. LANGUAGE MODEL APPLICATION
# ============================================================

def perplexity(
    probabilities: Sequence[float],
    base: float = DEFAULT_BASE,
) -> float:
    """Calculate perplexity from observed event probabilities.

    Perplexity = base ** average_negative_log_probability.

    These are observed event probabilities, not necessarily a
    normalized probability distribution.
    """
    if isinstance(probabilities, (str, bytes)):
        raise TypeError("Probabilities must be a sequence of numbers.")

    values = tuple(
    _validate_probability(value, name="Event probability")
    for value in probabilities
)

    if not values:
        raise ValueError("At least one event probability is required.")

    base = _validate_base(base)

    if any(probability == 0.0 for probability in values):
        return math.inf

    average_information = math.fsum(
        -_logarithm(probability, base)
        for probability in values
    ) / len(values)

    try:
        return base ** average_information
    except OverflowError:
        return math.inf
