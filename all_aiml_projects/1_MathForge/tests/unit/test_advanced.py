"""Tests for mathforge.linalg.advanced."""
import math

import pytest

from mathforge import Matrix, Vector
from mathforge.linalg.advanced import (
    basis,
    column_space,
    condition_number,
    dimension,
    gram_schmidt,
    is_subspace,
    least_squares,
    linear_independent,
    moore_penrose_inverse,
    null_space,
    orthogonal_complement,
    orthonormal_basis,
    pca,
    projection_matrix,
    pseudoinverse,
    solve,
    vector_space_dimension,
)


def close_vector(a, b, tol=1e-8):
    assert len(a) == len(b)
    assert all(math.isclose(x, y, abs_tol=tol, rel_tol=tol) for x, y in zip(a.values, b.values))


def test_linear_independence_true_and_false():
    assert linear_independent([Vector([1, 0]), Vector([0, 1])])
    assert not linear_independent([Vector([1, 2]), Vector([2, 4])])


def test_empty_vectors_independent_and_dimension_zero():
    assert linear_independent([])
    assert vector_space_dimension([]) == 0


def test_linear_independence_dimension_mismatch():
    with pytest.raises(ValueError):
        linear_independent([Vector([1, 2]), Vector([1])])


def test_span_is_subspace_and_ambient_dimension():
    assert is_subspace([Vector([1, 0]), Vector([0, 1])], ambient_dimension=2)
    assert not is_subspace([Vector([1, 0])], ambient_dimension=3)


def test_basis_and_dimension_remove_dependent_vectors():
    vectors = [Vector([1, 0]), Vector([0, 1]), Vector([1, 1])]
    result = basis(vectors)
    assert len(result) == 2
    assert dimension(vectors) == 2


def test_column_space_basis():
    A = Matrix([[1, 2, 3], [0, 1, 1], [1, 3, 4]])
    cols = column_space(A)
    assert len(cols) == 2
    assert all(len(v) == 3 for v in cols)


def test_null_space_basis_and_equation():
    A = Matrix([[1, 2, 3], [2, 4, 6]])
    ns = null_space(A)
    assert len(ns) == 2
    for v in ns:
        close_vector(Vector([sum(a * x for a, x in zip(row, v.values)) for row in A.values]), Vector([0, 0]))


def test_orthogonal_complement():
    comp = orthogonal_complement([Vector([1, 0, 0])])
    assert len(comp) == 2
    assert all(math.isclose(v.dot(Vector([1, 0, 0])), 0, abs_tol=1e-8) for v in comp)


def test_gram_schmidt_orthonormal():
    q = gram_schmidt([Vector([1, 1, 0]), Vector([1, 0, 1])])
    assert len(q) == 2
    assert all(math.isclose(v.magnitude(), 1, abs_tol=1e-8) for v in q)
    assert math.isclose(q[0].dot(q[1]), 0, abs_tol=1e-8)


def test_orthonormal_basis_alias():
    q = orthonormal_basis([Vector([3, 0]), Vector([1, 2])])
    assert len(q) == 2


def test_least_squares_exact_solution():
    A = Matrix([[1, 0], [0, 1], [1, 1]])
    x = least_squares(A, Vector([2, 3, 5]))
    close_vector(x, Vector([2, 3]))


def test_least_squares_rejects_rank_deficiency():
    with pytest.raises(ValueError):
        least_squares(Matrix([[1, 2], [2, 4], [3, 6]]), Vector([1, 2, 3]))


def test_condition_number_identity():
    assert math.isclose(condition_number(Matrix([[1, 0], [0, 1]])), 1.0, abs_tol=1e-8)


def test_condition_number_singular_is_infinite():
    assert math.isinf(condition_number(Matrix([[1, 2], [2, 4]])))


def test_projection_matrix_properties():
    P = projection_matrix(Matrix([[1], [1], [0]]))
    assert (P @ P).is_close(P, abs_tol=1e-8)
    assert P.T.is_close(P, abs_tol=1e-8)


def test_pseudoinverse_square_inverse_case():
    A = Matrix([[2, 0], [0, 4]])
    pinv = pseudoinverse(A)
    expected = Matrix([[0.5, 0], [0, 0.25]])
    assert pinv.is_close(expected, abs_tol=1e-8)
    assert moore_penrose_inverse(A).is_close(expected, abs_tol=1e-8)


def test_pseudoinverse_moore_penrose_identities():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    P = pseudoinverse(A)
    assert (A @ P @ A).is_close(A, abs_tol=1e-7)
    assert (P @ A @ P).is_close(P, abs_tol=1e-7)
    assert (A @ P).T.is_close(A @ P, abs_tol=1e-7)
    assert (P @ A).T.is_close(P @ A, abs_tol=1e-7)


def test_solve_linear_system():
    x = solve(Matrix([[2, 1], [1, 3]]), Vector([5, 6]))
    close_vector(x, Vector([1.8, 1.4]))


def test_solve_rejects_singular_matrix():
    with pytest.raises(ValueError):
        solve(Matrix([[1, 2], [2, 4]]), Vector([1, 2]))


def test_pca_shapes_and_variance():
    X = Matrix([[2, 0], [0, 2], [3, 0], [0, 3]])
    result = pca(X, n_components=2)
    assert result.components.shape == (2, 2)
    assert result.scores.shape == (4, 2)
    assert math.isclose(sum(result.explained_variance_ratio), 1.0, abs_tol=1e-8)


def test_pca_one_component():
    result = pca(Matrix([[1, 2], [2, 4], [3, 6]]), n_components=1)
    assert result.components.shape == (1, 2)
    assert result.scores.shape == (3, 1)
    assert result.explained_variance[0] > 0


def test_validation_tolerance_and_nonfinite():
    with pytest.raises(ValueError):
        linear_independent([Vector([1])], tol=0)
    with pytest.raises(ValueError):
        null_space(Matrix([[float("nan")]]))
