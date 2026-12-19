"""Comprehensive tests for MathForge's Vector implementation.

The suite combines deterministic examples, edge-case regression tests, and
Hypothesis properties. Core algorithms are tested independently of NumPy,
SciPy, and scikit-learn.
"""

import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mathforge.linalg.vectors import Vector

# ---------------------------------------------------------------------------
# Construction, representation, and immutability
# ---------------------------------------------------------------------------

def test_vector_creation_and_values():
    assert Vector([2, 4, 6]).values == (2, 4, 6)


def test_vector_accepts_tuple():
    assert Vector((1, 2)).values == (1, 2)


def test_vector_dimension_and_length():
    vector = Vector([2, 4, 6])
    assert vector.dimension == 3
    assert len(vector) == 3


def test_vector_repr():
    assert repr(Vector([2, 4, 6])) == "Vector([2, 4, 6])"


@pytest.mark.parametrize("invalid", [None, 123, 1.5, "123", {1, 2}, {"x": 1}])
def test_constructor_rejects_non_list_or_tuple(invalid):
    with pytest.raises(TypeError):
        Vector(invalid)


def test_constructor_rejects_empty_list_and_tuple():
    with pytest.raises(ValueError):
        Vector([])
    with pytest.raises(ValueError):
        Vector(())


@pytest.mark.parametrize("invalid", ["x", None, object(), complex(1, 2), True, False])
def test_constructor_rejects_invalid_components(invalid):
    with pytest.raises(TypeError):
        Vector([1, invalid])


def test_constructor_copies_input_list():
    values = [1, 2, 3]
    vector = Vector(values)
    values[0] = 999
    assert vector.values == (1, 2, 3)


def test_values_are_immutable_tuple():
    vector = Vector([1, 2])
    assert isinstance(vector.values, tuple)
    with pytest.raises(TypeError):
        vector.values[0] = 9


def test_constructor_accepts_nan_and_infinity():
    vector = Vector([float("nan"), float("inf"), float("-inf")])
    assert math.isnan(vector.values[0])
    assert math.isinf(vector.values[1])
    assert math.isinf(vector.values[2])


def test_constructor_accepts_large_integer():
    value = 10**1000
    assert Vector([value]).values == (value,)


def test_constructor_preserves_negative_zero():
    value = Vector([-0.0]).values[0]
    assert math.copysign(1.0, value) == -1.0


# ---------------------------------------------------------------------------
# Shared validation behavior
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "method_name",
    [
        "add", "subtract", "dot", "euclidean_distance",
        "manhattan_distance", "cosine_similarity",
        "is_orthogonal", "projection_onto",
    ],
)
def test_binary_vector_methods_reject_non_vector(method_name):
    with pytest.raises(TypeError):
        getattr(Vector([1, 2]), method_name)([3, 4])


@pytest.mark.parametrize(
    "method_name",
    [
        "add", "subtract", "dot", "euclidean_distance",
        "manhattan_distance", "cosine_similarity",
        "is_orthogonal", "projection_onto",
    ],
)
def test_binary_vector_methods_reject_dimension_mismatch(method_name):
    with pytest.raises(ValueError):
        getattr(Vector([1, 2]), method_name)(Vector([1, 2, 3]))


# ---------------------------------------------------------------------------
# Addition and subtraction
# ---------------------------------------------------------------------------

def test_addition_and_subtraction_results():
    a, b = Vector([2, 4, 6]), Vector([1, 3, 5])
    assert a.add(b).values == (3, 7, 11)
    assert a.subtract(b).values == (1, 1, 1)


def test_addition_and_subtraction_do_not_mutate_inputs():
    a, b = Vector([2, 4]), Vector([1, 3])
    a.add(b)
    a.subtract(b)
    assert a.values == (2, 4)
    assert b.values == (1, 3)


def test_addition_and_subtraction_return_new_vectors():
    a, b = Vector([2, 4]), Vector([1, 3])
    assert a.add(b) is not a
    assert a.subtract(b) is not a


# ---------------------------------------------------------------------------
# Scalar multiplication and division
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("scalar", "expected"),
    [(3, (6, 12)), (-2, (-4, -8)), (0, (0, 0)), (0.5, (1.0, 2.0))],
)
def test_scalar_multiplication(scalar, expected):
    assert Vector([2, 4]).multiply(scalar).values == expected


@pytest.mark.parametrize(
    ("scalar", "expected"),
    [(2, (1.0, 2.0)), (-2, (-1.0, -2.0)), (0.5, (4.0, 8.0))],
)
def test_scalar_division(scalar, expected):
    assert Vector([2, 4]).divide(scalar).values == expected


@pytest.mark.parametrize("invalid", ["2", None, True, False, 1 + 2j])
def test_scalar_methods_reject_invalid_scalar(invalid):
    vector = Vector([2, 4])
    with pytest.raises(TypeError):
        vector.multiply(invalid)
    with pytest.raises(TypeError):
        vector.divide(invalid)


@pytest.mark.parametrize("zero", [0, 0.0, -0.0])
def test_scalar_division_rejects_zero(zero):
    with pytest.raises(ZeroDivisionError):
        Vector([2, 4]).divide(zero)


def test_scalar_operations_do_not_mutate_input():
    vector = Vector([2, 4])
    vector.multiply(3)
    vector.divide(2)
    assert vector.values == (2, 4)


# ---------------------------------------------------------------------------
# Dot product
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([2, 3, 4], [5, 6, 7], 56),
        ([1, 2], [3, 4], 11),
        ([5], [4], 20),
        ([2, -3, 4], [-1, 5, 2], -9),
        ([2, 3], [0, 0], 0),
    ],
)
def test_dot_product_examples(left, right, expected):
    assert Vector(left).dot(Vector(right)) == expected


def test_dot_product_uses_fsum_for_floating_point_cancellation():
    assert Vector([1e16, 1.0, -1e16]).dot(Vector([1.0, 1.0, 1.0])) == 1.0


def test_dot_product_propagates_nan():
    assert math.isnan(Vector([float("nan")]).dot(Vector([1.0])))


def test_dot_product_handles_infinity():
    assert math.isinf(Vector([float("inf")]).dot(Vector([1.0])))


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([3, 4], 5.0),
        ([2, 3, 6], 7.0),
        ([-3, -4], 5.0),
        ([0, 0, 0], 0.0),
        ([1.5, 2.0], 2.5),
    ],
)
def test_l2_norm_examples(values, expected):
    assert Vector(values).magnitude() == pytest.approx(expected)


def test_l2_norm_is_stable_for_large_finite_components():
    result = Vector([1e308, 1e308]).magnitude()
    assert math.isfinite(result)
    assert result == pytest.approx(math.sqrt(2) * 1e308)


def test_l2_norm_is_stable_for_subnormal_components():
    smallest = math.ulp(0.0)
    assert Vector([smallest, smallest]).magnitude() > 0.0


def test_l2_norm_infinity_takes_precedence_over_nan():
    assert math.isinf(Vector([float("nan"), float("inf")]).magnitude())


def test_l2_norm_propagates_nan_without_infinity():
    assert math.isnan(Vector([float("nan"), 1.0]).magnitude())


@pytest.mark.parametrize(
    ("values", "expected"),
    [([3, 4, 5], 12.0), ([-3, -4, -5], 12.0), ([0, 0], 0.0)],
)
def test_l1_norm_examples(values, expected):
    assert Vector(values).l1_norm() == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [([3, 4, 5], 5.0), ([-3, -7, -2], 7.0), ([0, 0], 0.0)],
)
def test_l_infinity_norm_examples(values, expected):
    assert Vector(values).linf_norm() == expected


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([3, 4], (0.6, 0.8)),
        ([2, 3, 6], (2 / 7, 3 / 7, 6 / 7)),
        ([-3, 4], (-0.6, 0.8)),
    ],
)
def test_normalization_examples(values, expected):
    assert Vector(values).normalize().values == pytest.approx(expected)


def test_normalization_rejects_zero_vector():
    with pytest.raises(ValueError):
        Vector([0, 0]).normalize()


@pytest.mark.parametrize(
    "values",
    [
        [float("inf"), 1.0],
        [float("-inf"), 1.0],
        [float("nan"), 1.0],
    ],
)
def test_normalization_rejects_non_finite_components(values):
    with pytest.raises(ValueError):
        Vector(values).normalize()


def test_normalization_handles_extreme_finite_values():
    result = Vector([1e308, 1e308]).normalize()
    assert result.values == pytest.approx((1 / math.sqrt(2),) * 2)
    assert result.magnitude() == pytest.approx(1.0)


def test_normalization_handles_subnormal_values():
    smallest = math.ulp(0.0)
    result = Vector([smallest, smallest]).normalize()
    assert result.values == pytest.approx((1 / math.sqrt(2),) * 2)


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def test_euclidean_distance_example():
    assert Vector([1, 2]).euclidean_distance(Vector([4, 6])) == 5.0


def test_euclidean_distance_handles_large_differences_without_squaring():
    result = Vector([1e308, 0.0]).euclidean_distance(Vector([-1e308, 0.0]))
    assert math.isinf(result)


def test_euclidean_distance_is_symmetric():
    a, b = Vector([1, -2, 3]), Vector([4, 6, -8])
    assert a.euclidean_distance(b) == b.euclidean_distance(a)


def test_manhattan_distance_example():
    assert Vector([1, 2]).manhattan_distance(Vector([4, 6])) == 7.0


def test_manhattan_distance_is_symmetric():
    a, b = Vector([1, -2, 3]), Vector([4, 6, -8])
    assert a.manhattan_distance(b) == b.manhattan_distance(a)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 2], [2, 4], 1.0),
        ([1, 2], [-1, -2], -1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 2], [3, 4], 11 / (math.sqrt(5) * 5)),
    ],
)
def test_cosine_similarity_examples(left, right, expected):
    assert Vector(left).cosine_similarity(Vector(right)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("left", "right"),
    [([0, 0], [1, 2]), ([1, 2], [0, 0])],
)
def test_cosine_similarity_rejects_zero_vector(left, right):
    with pytest.raises(ValueError):
        Vector(left).cosine_similarity(Vector(right))


def test_cosine_similarity_is_stable_across_extreme_scales():
    a = Vector([1e308, 1e308])
    b = Vector([1e-300, 1e-300])
    assert a.cosine_similarity(b) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ([float("nan"), 1.0], [1.0, 2.0]),
        ([1.0, 2.0], [float("nan"), 1.0]),
        ([float("inf"), 1.0], [1.0, 2.0]),
    ],
)
def test_cosine_similarity_returns_nan_for_non_finite_components(left, right):
    assert math.isnan(Vector(left).cosine_similarity(Vector(right)))


# ---------------------------------------------------------------------------
# Orthogonality and projection
# ---------------------------------------------------------------------------

def test_orthogonality_examples():
    assert Vector([1, 2]).is_orthogonal(Vector([2, -1]))
    assert not Vector([1, 2]).is_orthogonal(Vector([3, 4]))
    assert Vector([0, 0]).is_orthogonal(Vector([1, 2]))


def test_orthogonality_uses_absolute_tolerance():
    assert Vector([1, 1]).is_orthogonal(Vector([1, -1 + 1e-10]))
    assert not Vector([1, 1]).is_orthogonal(Vector([1, -1 + 1e-6]))


def test_projection_example():
    result = Vector([4, 3]).projection_onto(Vector([5, 0]))
    assert result.values == pytest.approx((4.0, 0.0))


def test_projection_of_zero_source_is_zero():
    result = Vector([0, 0]).projection_onto(Vector([1, 2]))
    assert result.values == pytest.approx((0.0, 0.0))


def test_projection_rejects_zero_target():
    with pytest.raises(ValueError):
        Vector([1, 2]).projection_onto(Vector([0, 0]))


def test_projection_handles_large_target_components():
    result = Vector([4.0, 3.0]).projection_onto(Vector([1e308, 0.0]))
    assert result.values == pytest.approx((4.0, 0.0))


def test_projection_rejects_non_finite_components():
    with pytest.raises(ValueError):
        Vector([1.0, 2.0]).projection_onto(Vector([float("inf"), 1.0]))


# ---------------------------------------------------------------------------
# Operator overloading
# ---------------------------------------------------------------------------

def test_add_subtract_multiply_reverse_multiply_divide_and_matmul_operators():
    a, b = Vector([2, 3]), Vector([4, 5])
    assert (a + b).values == (6, 8)
    assert (b - a).values == (2, 2)
    assert (a * 2).values == (4, 6)
    assert (2 * a).values == (4, 6)
    assert (b / 2).values == (2.0, 2.5)
    assert a @ b == 23


@pytest.mark.parametrize(
    ("operation", "right"),
    [
        (lambda a, b: a + b, 5),
        (lambda a, b: a - b, 5),
        (lambda a, b: a * b, "bad"),
        (lambda a, b: a / b, "bad"),
        (lambda a, b: a @ b, 5),
    ],
)
def test_operators_return_type_error_for_unsupported_operands(operation, right):
    with pytest.raises(TypeError):
        operation(Vector([1, 2]), right)


# ---------------------------------------------------------------------------
# Hypothesis property-based tests
# ---------------------------------------------------------------------------

FINITE_FLOATS = st.floats(
    allow_nan=False,
    allow_infinity=False,
    width=64,
    min_value=-1e100,
    max_value=1e100,
)
VECTOR_VALUES = st.lists(FINITE_FLOATS, min_size=1, max_size=12)


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, VECTOR_VALUES)
def test_property_addition_is_commutative(left, right):
    assume(len(left) == len(right))
    a, b = Vector(left), Vector(right)
    assert a.add(b).values == pytest.approx(b.add(a).values)


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, VECTOR_VALUES)
def test_property_subtraction_is_antisymmetric(left, right):
    assume(len(left) == len(right))
    a, b = Vector(left), Vector(right)
    assert a.subtract(b).values == pytest.approx(
        tuple(-value for value in b.subtract(a).values)
    )


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_subtracting_self_returns_zero(values):
    vector = Vector(values)
    assert vector.subtract(vector).values == pytest.approx(
        (0.0,) * len(values)
    )


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, st.floats(
    allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
))
def test_property_scalar_multiplication(values, scalar):
    vector = Vector(values)
    result = vector.multiply(scalar)
    assert result.values == pytest.approx(tuple(x * scalar for x in values))


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_l1_norm_is_at_least_l_infinity_norm(values):
    vector = Vector(values)
    assert vector.l1_norm() + 1e-12 >= vector.linf_norm()


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_l2_norm_is_nonnegative(values):
    assert Vector(values).magnitude() >= 0.0


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_normalized_vector_has_unit_magnitude(values):
    vector = Vector(values)
    assume(any(value != 0 for value in values))
    normalized = vector.normalize()
    assert normalized.magnitude() == pytest.approx(1.0, abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, VECTOR_VALUES)
def test_property_euclidean_distance_is_symmetric(left, right):
    assume(len(left) == len(right))
    a, b = Vector(left), Vector(right)
    assert a.euclidean_distance(b) == pytest.approx(b.euclidean_distance(a))


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, VECTOR_VALUES)
def test_property_manhattan_distance_is_symmetric(left, right):
    assume(len(left) == len(right))
    a, b = Vector(left), Vector(right)
    assert a.manhattan_distance(b) == pytest.approx(b.manhattan_distance(a))


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES, VECTOR_VALUES)
def test_property_cosine_similarity_is_symmetric(left, right):
    assume(len(left) == len(right))
    if all(value == 0 for value in left) or all(value == 0 for value in right):
        return
    a, b = Vector(left), Vector(right)
    assert a.cosine_similarity(b) == pytest.approx(
        b.cosine_similarity(a), abs=1e-12
    )


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_cosine_similarity_of_vector_with_itself_is_one(values):
    assume(any(value != 0 for value in values))
    vector = Vector(values)
    assert vector.cosine_similarity(vector) == pytest.approx(1.0, abs=1e-12)



@settings(max_examples=150, deadline=None)
@given(
    dimension=st.integers(min_value=1, max_value=12),
    data=st.data(),
)
def test_property_projection_is_orthogonal_to_residual(
    dimension,
    data,
):
    source_values = data.draw(
        st.lists(
            st.floats(
                min_value=-1e100,
                max_value=1e100,
                allow_nan=False,
                allow_infinity=False,
                width=64,
            ),
            min_size=dimension,
            max_size=dimension,
        )
    )

    target_values = data.draw(
        st.lists(
            st.floats(
                min_value=-1e100,
                max_value=1e100,
                allow_nan=False,
                allow_infinity=False,
                width=64,
        ),
            min_size=dimension,
            max_size=dimension,
        )
    )

    assume(any(value != 0 for value in target_values))

    source = Vector(source_values)
    target = Vector(target_values)

    projection = source.projection_onto(target)
    residual = source - projection

    residual_dot = residual.dot(target)

    scale = max(
        1.0,
        source.magnitude() * target.magnitude(),
    )

    assert abs(residual_dot) <= 1e-10 * scale


@settings(max_examples=150, deadline=None)
@given(VECTOR_VALUES)
def test_property_operations_do_not_mutate_original_vector(values):
    vector = Vector(values)
    original = vector.values
    vector.magnitude()
    vector.l1_norm()
    vector.linf_norm()
    if any(value != 0 for value in values):
        vector.normalize()
    assert vector.values == original
