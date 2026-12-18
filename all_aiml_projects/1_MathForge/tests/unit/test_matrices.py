
"""Comprehensive tests for the MathForge Matrix module."""


import pytest
from hypothesis import given
from hypothesis import strategies as st

from mathforge import Matrix, Vector

# =============================================================
# 1. CONSTRUCTION AND VALIDATION
# =============================================================

def test_matrix_construction():
    A = Matrix([[1, 2], [3, 4]])
    assert A.values == ((1, 2), (3, 4))


def test_matrix_empty_rejected():
    with pytest.raises(ValueError):
        Matrix([])


def test_matrix_empty_row_rejected():
    with pytest.raises(ValueError):
        Matrix([[]])


def test_matrix_non_rectangular_rejected():
    with pytest.raises(ValueError):
        Matrix([[1, 2], [3]])


def test_matrix_invalid_outer_type():
    with pytest.raises(TypeError):
        Matrix("123")


def test_matrix_invalid_row_type():
    with pytest.raises(TypeError):
        Matrix([[1, 2], "invalid"])


@pytest.mark.parametrize("value", [True, False, "2", None, complex(1, 2)])
def test_matrix_invalid_elements(value):
    with pytest.raises(TypeError):
        Matrix([[value]])


def test_matrix_immutable_storage():
    A = Matrix([[1, 2], [3, 4]])

    assert isinstance(A.values, tuple)
    assert all(isinstance(row, tuple) for row in A.values)


# =============================================================
# 2. SHAPE AND DIMENSIONS
# =============================================================

def test_matrix_shape():
    A = Matrix([[1, 2, 3], [4, 5, 6]])

    assert A.shape == (2, 3)
    assert A.rows == 2
    assert A.columns == 3
    assert len(A) == 2


def test_matrix_representation():
    A = Matrix([[1, 2], [3, 4]])

    assert repr(A) == "Matrix([[1, 2], [3, 4]])"
    assert str(A) == "[1  2]\n[3  4]"


# =============================================================
# 3. INDEXING
# =============================================================

def test_row_access():
    A = Matrix([[1, 2], [3, 4]])
    assert A[0] == (1, 2)


def test_element_access():
    A = Matrix([[1, 2], [3, 4]])
    assert A[1, 0] == 3


def test_negative_indexing():
    A = Matrix([[1, 2], [3, 4]])

    assert A[-1] == (3, 4)
    assert A[-1, -1] == 4


def test_index_out_of_range():
    A = Matrix([[1, 2]])

    with pytest.raises(IndexError):
        _ = A[5, 0]


@pytest.mark.parametrize("key", [True, 1.5, "0"])
def test_invalid_row_index(key):
    A = Matrix([[1, 2]])

    with pytest.raises(TypeError):
        _ = A[key]


def test_invalid_element_index():
    A = Matrix([[1, 2]])

    with pytest.raises(IndexError):
        _ = A[0, 1, 2]


def test_invalid_index_type():
    A = Matrix([[1, 2]])

    with pytest.raises(TypeError):
        _ = A[True, 0]


# =============================================================
# 4. MATRIX ADDITION
# =============================================================

def test_addition():
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[5, 6], [7, 8]])

    assert A.add(B).values == ((6, 8), (10, 12))


def test_addition_rectangular():
    A = Matrix([[1, 2, 3]])
    B = Matrix([[4, 5, 6]])

    assert A.add(B).values == ((5, 7, 9),)


def test_addition_negative_values():
    A = Matrix([[-1, 2]])
    B = Matrix([[3, -4]])

    assert A.add(B).values == ((2, -2),)


def test_addition_invalid_type():
    with pytest.raises(TypeError):
        Matrix([[1]]).add([[2]])


def test_addition_incompatible_dimensions():
    with pytest.raises(ValueError):
        Matrix([[1, 2]]).add(Matrix([[1], [2]]))


def test_addition_immutability():
    A = Matrix([[1, 2]])
    B = Matrix([[3, 4]])

    original_a = A.values
    original_b = B.values

    A.add(B)

    assert A.values == original_a
    assert B.values == original_b


# =============================================================
# 5. MATRIX SUBTRACTION
# =============================================================

def test_subtraction():
    A = Matrix([[5, 6], [7, 8]])
    B = Matrix([[1, 2], [3, 4]])

    assert A.subtract(B).values == ((4, 4), (4, 4))


def test_subtraction_self():
    A = Matrix([[1, 2], [3, 4]])

    assert A.subtract(A).values == ((0, 0), (0, 0))


def test_subtraction_invalid_type():
    with pytest.raises(TypeError):
        Matrix([[1]]).subtract(2)


def test_subtraction_incompatible_dimensions():
    with pytest.raises(ValueError):
        Matrix([[1, 2]]).subtract(Matrix([[1]]))


# =============================================================
# 6. SCALAR MULTIPLICATION
# =============================================================

def test_scalar_multiplication():
    A = Matrix([[1, 2], [3, 4]])

    assert A.multiply_scalar(2).values == ((2, 4), (6, 8))


def test_scalar_multiplication_negative():
    A = Matrix([[1, -2]])

    assert A.multiply_scalar(-2).values == ((-2, 4),)


def test_scalar_multiplication_zero():
    A = Matrix([[1, 2]])

    assert A.multiply_scalar(0).values == ((0, 0),)


def test_scalar_multiplication_float():
    A = Matrix([[2, 4]])

    assert A.multiply_scalar(0.5).values == ((1.0, 2.0),)


@pytest.mark.parametrize("scalar", [True, "2", None, complex(1, 2)])
def test_scalar_multiplication_invalid(scalar):
    with pytest.raises(TypeError):
        Matrix([[1]]).multiply_scalar(scalar)


# =============================================================
# 7. SCALAR DIVISION
# =============================================================

def test_scalar_division():
    A = Matrix([[2, 4], [6, 8]])

    assert A.divide_scalar(2).values == (
        (1.0, 2.0),
        (3.0, 4.0)
    )


def test_scalar_division_negative():
    A = Matrix([[2, 4]])

    assert A.divide_scalar(-2).values == ((-1.0, -2.0),)


def test_scalar_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        Matrix([[1]]).divide_scalar(0)


def test_scalar_division_invalid():
    with pytest.raises(TypeError):
        Matrix([[1]]).divide_scalar(True)


# =============================================================
# 8. TRANSPOSE
# =============================================================

def test_transpose_square():
    A = Matrix([[1, 2], [3, 4]])

    assert A.transpose().values == ((1, 3), (2, 4))


def test_transpose_rectangular():
    A = Matrix([[1, 2, 3], [4, 5, 6]])

    assert A.transpose().values == (
        (1, 4),
        (2, 5),
        (3, 6)
    )


def test_transpose_single_row():
    A = Matrix([[1, 2, 3]])

    assert A.T.values == ((1,), (2,), (3,))


def test_transpose_twice():
    A = Matrix([[1, 2], [3, 4]])

    assert A.transpose().transpose() == A


# =============================================================
# 9. MATRIX MULTIPLICATION
# =============================================================

def test_matrix_multiplication():
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[5, 6], [7, 8]])

    assert A.matmul(B).values == ((19, 22), (43, 50))


def test_matrix_multiplication_rectangular():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    B = Matrix([[7, 8], [9, 10], [11, 12]])

    assert A.matmul(B).values == ((58, 64), (139, 154))


def test_matrix_multiplication_incompatible():
    with pytest.raises(ValueError):
        Matrix([[1, 2]]).matmul(Matrix([[1, 2]]))


def test_matrix_multiplication_identity():
    A = Matrix([[1, 2], [3, 4]])

    assert A.matmul(Matrix.identity(2)) == A


def test_matrix_multiplication_zero():
    A = Matrix([[1, 2], [3, 4]])

    assert A.matmul(Matrix.zeros(2, 2)) == Matrix.zeros(2, 2)


# =============================================================
# 10. MATRIX-VECTOR MULTIPLICATION
# =============================================================

def test_matrix_vector_multiplication():
    A = Matrix([[1, 2], [3, 4]])
    v = Vector([5, 6])

    result = A.matmul_vector(v)

    assert result.values == (17, 39)


def test_matrix_vector_invalid_dimension():
    A = Matrix([[1, 2]])
    v = Vector([1, 2, 3])

    with pytest.raises(ValueError):
        A.matmul_vector(v)


def test_matrix_vector_invalid_type():
    with pytest.raises(TypeError):
        Matrix([[1]]).matmul_vector([1])


# =============================================================
# 11. TRACE
# =============================================================

def test_trace():
    A = Matrix([[1, 2], [3, 4]])

    assert A.trace() == 5


def test_trace_non_square():
    with pytest.raises(ValueError):
        Matrix([[1, 2, 3], [4, 5, 6]]).trace()


# =============================================================
# 12–13. IDENTITY AND ZERO MATRICES
# =============================================================

def test_identity():
    assert Matrix.identity(3).values == (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1)
    )


def test_identity_invalid_dimension():
    with pytest.raises(ValueError):
        Matrix.identity(0)


def test_identity_boolean():
    with pytest.raises(TypeError):
        Matrix.identity(True)


def test_zeros():
    assert Matrix.zeros(2, 3).values == (
        (0, 0, 0),
        (0, 0, 0)
    )


def test_zeros_invalid_dimensions():
    with pytest.raises(ValueError):
        Matrix.zeros(0, 2)


# =============================================================
# 14. DETERMINANT
# =============================================================

def test_determinant_1x1():
    assert Matrix([[5]]).determinant() == pytest.approx(5)


def test_determinant_2x2():
    A = Matrix([[1, 2], [3, 4]])

    assert A.determinant() == pytest.approx(-2)


def test_determinant_3x3():
    A = Matrix([
        [6, 1, 1],
        [4, -2, 5],
        [2, 8, 7]
    ])

    assert A.determinant() == pytest.approx(-306)


def test_determinant_singular():
    A = Matrix([[1, 2], [2, 4]])

    assert A.determinant() == pytest.approx(0)


def test_determinant_non_square():
    with pytest.raises(ValueError):
        Matrix([[1, 2, 3]]).determinant()


# =============================================================
# 15. INVERSE
# =============================================================

def test_inverse():
    A = Matrix([[4, 7], [2, 6]])

    expected = Matrix([
        [0.6, -0.7],
        [-0.2, 0.4]
    ])

    assert A.inverse().is_close(expected)


def test_inverse_identity():
    A = Matrix.identity(3)

    assert A.inverse().is_close(A)


def test_inverse_singular():
    A = Matrix([[1, 2], [2, 4]])

    with pytest.raises(ValueError):
        A.inverse()


def test_inverse_non_square():
    with pytest.raises(ValueError):
        Matrix([[1, 2, 3]]).inverse()


# =============================================================
# 16. RANK
# =============================================================

def test_rank_full():
    assert Matrix([[1, 2], [3, 4]]).rank() == 2


def test_rank_dependent():
    assert Matrix([[1, 2], [2, 4]]).rank() == 1


def test_rank_zero_matrix():
    assert Matrix.zeros(3, 2).rank() == 0


def test_rank_rectangular():
    A = Matrix([[1, 2, 3], [2, 4, 6]])

    assert A.rank() == 1


# =============================================================
# 17. RREF
# =============================================================

def test_rref():
    A = Matrix([
        [1, 2],
        [3, 4]
    ])

    expected = Matrix([
        [1, 0],
        [0, 1]
    ])

    assert A.rref().is_close(expected)


def test_rref_rectangular():
    A = Matrix([
        [1, 2, 3],
        [2, 4, 6]
    ])

    expected = Matrix([
        [1, 2, 3],
        [0, 0, 0]
    ])

    assert A.rref().is_close(expected)


# =============================================================
# 18. ECHELON FORM
# =============================================================

def test_echelon_form():
    A = Matrix([
        [1, 2],
        [3, 4]
    ])

    result = A.echelon_form()

    assert result[1, 0] == pytest.approx(0)
    assert result[0, 0] != 0
    assert result[1, 1] != 0


def test_echelon_form_rank():
    A = Matrix([
        [1, 2],
        [2, 4]
    ])

    assert A.echelon_form().rank() == 1


# =============================================================
# 19. LU DECOMPOSITION
# =============================================================

def test_lu_decomposition():
    A = Matrix([
        [4, 3],
        [6, 3]
    ])

    P, L, U = A.lu_decomposition()

    assert P.matmul(A).is_close(L.matmul(U))


def test_lu_decomposition_requires_square():
    with pytest.raises(ValueError):
        Matrix([[1, 2, 3]]).lu_decomposition()


def test_lu_decomposition_singular():
    with pytest.raises(ValueError):
        Matrix([[1, 2], [2, 4]]).lu_decomposition()


def test_lu_decomposition_pivoting():
    A = Matrix([
        [0, 1],
        [1, 0]
    ])

    P, L, U = A.lu_decomposition()

    assert P.matmul(A).is_close(L.matmul(U))


# =============================================================
# 20. QR DECOMPOSITION
# =============================================================

def test_qr_decomposition():
    A = Matrix([
        [12, -51],
        [6, 167],
        [-4, 24]
    ])

    Q, R = A.qr_decomposition()

    assert Q.matmul(R).is_close(A, abs_tol=1e-9)

    identity = Matrix.identity(Q.columns)

    assert Q.transpose().matmul(Q).is_close(identity, abs_tol=1e-9)


def test_qr_rectangular_shapes():
    A = Matrix([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    Q, R = A.qr_decomposition()

    assert Q.shape == (3, 2)
    assert R.shape == (2, 2)
    assert Q.matmul(R).is_close(A)


# =============================================================
# 21–22. EIGENVALUES AND EIGENVECTORS
# =============================================================

def test_eigenvalues_symmetric():
    A = Matrix([
        [2, 0],
        [0, 3]
    ])

    values = A.eigenvalues()

    assert values == pytest.approx([3, 2])


def test_eigenvectors():
    A = Matrix([
        [2, 0],
        [0, 3]
    ])

    values = A.eigenvalues()
    vectors = A.eigenvectors()

    for j, eigenvalue in enumerate(values):
        vector = Matrix([
            [vectors[i, j]]
            for i in range(vectors.rows)
        ])

        left = A.matmul(vector)
        right = vector.multiply_scalar(eigenvalue)

        assert left.is_close(right)


def test_eigenvalues_non_symmetric_rejected():
    A = Matrix([[1, 2], [0, 1]])

    with pytest.raises(ValueError):
        A.eigenvalues()


# =============================================================
# 23. SINGULAR VALUE DECOMPOSITION
# =============================================================

def test_svd_reconstruction():
    A = Matrix([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    U, S, Vt = A.svd()

    reconstructed = U.matmul(S).matmul(Vt)

    assert reconstructed.is_close(A, abs_tol=1e-8)


def test_svd_shapes():
    A = Matrix([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    U, S, Vt = A.svd()

    assert U.shape == (3, 2)
    assert S.shape == (2, 2)
    assert Vt.shape == (2, 2)


def test_svd_singular_values_nonnegative():
    A = Matrix([[1, 2], [3, 4]])

    _, S, _ = A.svd()

    for i in range(S.rows):
        assert S[i, i] >= 0


def test_svd_rank_deficient():
    A = Matrix([
        [1, 2],
        [2, 4]
    ])

    U, S, Vt = A.svd()

    assert U.matmul(S).matmul(Vt).is_close(A, abs_tol=1e-8)


# =============================================================
# 24–29. OPERATORS AND EQUALITY
# =============================================================

def test_add_operator():
    assert Matrix([[1]]) + Matrix([[2]]) == Matrix([[3]])


def test_subtract_operator():
    assert Matrix([[5]]) - Matrix([[2]]) == Matrix([[3]])


def test_multiply_operator():
    assert Matrix([[2]]) * 3 == Matrix([[6]])


def test_reverse_multiply_operator():
    assert 3 * Matrix([[2]]) == Matrix([[6]])


def test_divide_operator():
    assert Matrix([[6]]) / 2 == Matrix([[3.0]])


def test_matmul_operator():
    assert (
        Matrix([[1, 2]]) @ Matrix([[3], [4]])
    ) == Matrix([[11]])


def test_matrix_equality():
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[1, 2], [3, 4]])

    assert A == B


def test_matrix_inequality():
    assert Matrix([[1]]) != Matrix([[2]])


def test_matrix_equality_shape():
    assert Matrix([[1, 2]]) != Matrix([[1], [2]])


def test_approximate_equality():
    A = Matrix([[1.000000001]])
    B = Matrix([[1.0]])

    assert A.is_close(B)


# =============================================================
# 30. NUMERICAL STABILITY
# =============================================================

def test_finite_matrix_determinant():
    A = Matrix([[1.0, 0.0], [0.0, 1.0]])

    assert A.determinant() == pytest.approx(1.0)


def test_nan_rejected_by_determinant():
    A = Matrix([[float("nan")]])

    with pytest.raises(ValueError):
        A.determinant()


def test_infinity_rejected_by_inverse():
    A = Matrix([[float("inf")]])

    with pytest.raises(ValueError):
        A.inverse()


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        Matrix([[1]]).rank(tol=0)


# =============================================================
# 31. HYPOTHESIS PROPERTY-BASED TESTING
# =============================================================

finite_numbers = st.integers(min_value=-100, max_value=100)


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_addition_commutative(a, b, c, d):
    A = Matrix([[a, b], [c, d]])
    B = Matrix([[d, c], [b, a]])

    assert A.add(B) == B.add(A)


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_subtraction_self(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert A.subtract(A) == Matrix.zeros(2, 2)


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_scalar_identity(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert A.multiply_scalar(1) == A


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_scalar_zero(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert A.multiply_scalar(0) == Matrix.zeros(2, 2)


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_double_transpose(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert A.T.T == A


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_identity_multiplication(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert A @ Matrix.identity(2) == A
    assert Matrix.identity(2) @ A == A


@given(
    a=finite_numbers,
    b=finite_numbers,
    c=finite_numbers,
    d=finite_numbers
)
def test_property_rank_bounds(a, b, c, d):
    A = Matrix([[a, b], [c, d]])

    assert 0 <= A.rank() <= min(A.rows, A.columns)


@given(
    a=st.integers(min_value=-100, max_value=100),
    b=st.integers(min_value=-100, max_value=100),
)
def test_property_addition_zero(a, b):
    A = Matrix([[a, b]])

    assert A.add(Matrix.zeros(1, 2)) == A


# =============================================================
# 32. PUBLIC API AND RETURN TYPES
# =============================================================

def test_public_matrix_import():
    from mathforge import Matrix as PublicMatrix

    assert PublicMatrix is Matrix


def test_operations_return_matrix():
    A = Matrix([[1, 2], [3, 4]])

    assert isinstance(A.add(A), Matrix)
    assert isinstance(A.subtract(A), Matrix)
    assert isinstance(A.transpose(), Matrix)
    assert isinstance(A.rref(), Matrix)
    assert isinstance(A.echelon_form(), Matrix)
    assert isinstance(A.inverse(), Matrix)

def test_determinant_row_swap():
    A = Matrix([
        [0, 1],
        [1, 0],
    ])

    assert A.determinant() == pytest.approx(-1)


def test_inverse_with_pivoting():
    A = Matrix([
        [0, 2],
        [1, 3],
    ])

    result = A @ A.inverse()

    assert result.is_close(Matrix.identity(2))


def test_inverse_small_values():
    A = Matrix([
        [1e-4, 0],
        [0, 2e-4],
    ])

    assert (A @ A.inverse()).is_close(
        Matrix.identity(2),
        abs_tol=1e-8,
    )


def test_rank_rectangular_zero_rows():
    A = Matrix([
        [1, 2, 3],
        [0, 0, 0],
        [2, 4, 6],
    ])

    assert A.rank() == 1


def test_transpose_rectangular():
    A = Matrix([
        [1, 2, 3],
        [4, 5, 6],
    ])

    assert A.T.shape == (3, 2)


def test_qr_reconstruction():
    A = Matrix([
        [1, 2],
        [3, 4],
        [5, 6],
    ])

    Q, R = A.qr_decomposition()

    assert (Q @ R).is_close(A, abs_tol=1e-8)


def test_svd_reconstruction():
    A = Matrix([
        [1, 2],
        [3, 4],
        [5, 6],
    ])

    U, S, Vt = A.svd()

    assert (U @ S @ Vt).is_close(A, abs_tol=1e-7)


def test_approximate_equality():
    A = Matrix([[1.000000001]])
    B = Matrix([[1.0]])

    assert A.is_close(B)


def test_nan_rejected_by_inverse():
    A = Matrix([
        [float("nan"), 0],
        [0, 1],
    ])

    with pytest.raises(ValueError):
        A.inverse()


def test_infinity_rejected_by_determinant():
    A = Matrix([
        [float("inf"), 0],
        [0, 1],
    ])

    with pytest.raises(ValueError):
        A.determinant()


def test_invalid_relative_tolerance():
    A = Matrix([[1]])
    B = Matrix([[1]])

    with pytest.raises(ValueError):
        A.is_close(B, rel_tol=-1)


def test_invalid_absolute_tolerance():
    A = Matrix([[1]])
    B = Matrix([[1]])

    with pytest.raises(ValueError):
        A.is_close(B, abs_tol=float("nan"))


def test_matrix_equality_different_dimensions():
    A = Matrix([[1, 2]])
    B = Matrix([[1], [2]])

    assert A != B


def test_matrix_multiplication_associativity():
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[2, 0], [1, 2]])
    C = Matrix([[1, 3], [0, 1]])

    assert ((A @ B) @ C).is_close(A @ (B @ C))