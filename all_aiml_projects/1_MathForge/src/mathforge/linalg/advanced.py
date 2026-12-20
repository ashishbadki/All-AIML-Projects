"""Advanced numerical linear algebra for MathForge.

All algorithms use the Python standard library and MathForge's immutable
Matrix/Vector types. The supported domain is finite-dimensional real R^n.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .matrices import Matrix
from .vectors import Vector

DEFAULT_TOL = 1e-12


def _tol(tol: float) -> float:
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive number")
    return float(tol)


def _finite_matrix(A: Matrix) -> list[list[float]]:
    if not isinstance(A, Matrix):
        raise TypeError("A must be a Matrix")
    data = [[float(x) for x in row] for row in A.values]
    if any(not math.isfinite(x) for row in data for x in row):
        raise ValueError("operation requires finite matrix entries")
    return data


def _finite_vector(v: Vector) -> list[float]:
    if not isinstance(v, Vector):
        raise TypeError("expected a Vector")
    data = [float(x) for x in v.values]
    if any(not math.isfinite(x) for x in data):
        raise ValueError("operation requires finite vector entries")
    return data


def _rref(data: Sequence[Sequence[float]], tol: float) -> tuple[list[list[float]], list[int]]:
    """Scaled partial-pivot Gauss-Jordan elimination; returns pivots too."""
    a = [list(map(float, row)) for row in data]
    if not a or not a[0]:
        raise ValueError("matrix must be non-empty")
    m, n = len(a), len(a[0])
    if any(len(row) != n for row in a):
        raise ValueError("matrix must be rectangular")
    pivots: list[int] = []
    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break
        candidate = max(range(pivot_row, m), key=lambda r: abs(a[r][col]))
        scale = max((abs(x) for row in a[candidate:] for x in row), default=1.0)
        if abs(a[candidate][col]) <= tol * max(1.0, scale):
            continue
        a[pivot_row], a[candidate] = a[candidate], a[pivot_row]
        pivot = a[pivot_row][col]
        a[pivot_row] = [x / pivot for x in a[pivot_row]]
        for r in range(m):
            if r == pivot_row:
                continue
            factor = a[r][col]
            if abs(factor) > tol:
                a[r] = [x - factor * y for x, y in zip(a[r], a[pivot_row])]
        a[pivot_row][col] = 1.0
        for r in range(m):
            if r != pivot_row and abs(a[r][col]) <= tol:
                a[r][col] = 0.0
        pivots.append(col)
        pivot_row += 1
    return a, pivots


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.hypot(*a)


def _columns(data: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[data[i][j] for i in range(len(data))] for j in range(len(data[0]))]


def _orthonormalize(vectors: Sequence[Sequence[float]], tol: float) -> list[list[float]]:
    basis: list[list[float]] = []
    for source in vectors:
        v = list(map(float, source))
        original = _norm(v)
        if original <= tol:
            continue
        # Modified Gram-Schmidt with a second pass for re-orthogonalization.
        for _ in range(2):
            for q in basis:
                coefficient = _dot(q, v)
                v = [x - coefficient * y for x, y in zip(v, q)]
        length = _norm(v)
        if length > tol * max(1.0, original):
            basis.append([x / length for x in v])
    return basis


def linear_independent(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> bool:
    """Return whether the supplied vectors are linearly independent."""
    tol = _tol(tol)
    if not vectors:
        return True
    raw = [_finite_vector(v) for v in vectors]
    dimension = len(raw[0])
    if any(len(v) != dimension for v in raw):
        raise ValueError("all vectors must have the same dimension")
    _, pivots = _rref(_columns(raw), tol)
    return len(pivots) == len(raw)


def vector_space_dimension(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> int:
    """Dimension of the span of vectors in R^n (rank of the column matrix)."""
    tol = _tol(tol)
    if not vectors:
        return 0
    raw = [_finite_vector(v) for v in vectors]
    if any(len(v) != len(raw[0]) for v in raw):
        raise ValueError("all vectors must have the same dimension")
    return len(_rref(_columns(raw), tol)[1])


def is_subspace(vectors: Sequence[Vector], *, ambient_dimension: int | None = None,
                tol: float = DEFAULT_TOL) -> bool:
    """A finite list defines its span, which is always a subspace of R^n.

    For a supplied finite generating set, this checks consistent ambient
    dimension; arbitrary membership/closure cannot be inferred from samples.
    """
    _tol(tol)
    if not vectors:
        return ambient_dimension is None or (isinstance(ambient_dimension, int) and ambient_dimension > 0)
    raw = [_finite_vector(v) for v in vectors]
    n = len(raw[0])
    if ambient_dimension is not None and ambient_dimension != n:
        return False
    return all(len(v) == n for v in raw)


def basis(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> tuple[Vector, ...]:
    """Return a basis for the span, selecting independent original vectors."""
    tol = _tol(tol)
    if not vectors:
        return ()
    raw = [_finite_vector(v) for v in vectors]
    if any(len(v) != len(raw[0]) for v in raw):
        raise ValueError("all vectors must have the same dimension")
    chosen: list[Vector] = []
    columns: list[list[float]] = []
    rank = 0
    for vector, values in zip(vectors, raw):
        trial = columns + [values]
        new_rank = len(_rref(_columns(trial), tol)[1])
        if new_rank > rank:
            chosen.append(vector)
            columns.append(values)
            rank = new_rank
    return tuple(chosen)


def dimension(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> int:
    """Return the dimension of the span of the supplied vectors."""
    return len(basis(vectors, tol=tol))


def column_space(A: Matrix, *, tol: float = DEFAULT_TOL) -> tuple[Vector, ...]:
    """Basis for Col(A), returned as original columns at pivot indices."""
    tol = _tol(tol)
    data = _finite_matrix(A)
    _, pivots = _rref(data, tol)
    cols = _columns(data)
    return tuple(Vector(cols[j]) for j in pivots)


def null_space(A: Matrix, *, tol: float = DEFAULT_TOL) -> tuple[Vector, ...]:
    """Return a basis for Null(A), using free-variable parameterization."""
    tol = _tol(tol)
    rref, pivots = _rref(_finite_matrix(A), tol)
    n = len(rref[0])
    free = [j for j in range(n) if j not in pivots]
    result: list[Vector] = []
    for free_col in free:
        x = [0.0] * n
        x[free_col] = 1.0
        for row, pivot_col in enumerate(pivots):
            x[pivot_col] = -rref[row][free_col]
        result.append(Vector(x))
    return tuple(result)


def orthogonal_complement(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> tuple[Vector, ...]:
    """Return an orthonormal basis for the orthogonal complement in R^n."""
    tol = _tol(tol)
    if not vectors:
        raise ValueError("at least one vector is required to determine ambient dimension")
    raw = [_finite_vector(v) for v in vectors]
    n = len(raw[0])
    if any(len(v) != n for v in raw):
        raise ValueError("all vectors must have the same dimension")
    q = _orthonormalize(raw, tol)
    standard = [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)]
    complement = _orthonormalize(q + standard, tol)[len(q):]
    return tuple(Vector(v) for v in complement)


def gram_schmidt(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL,
                 reorthogonalize: bool = True) -> tuple[Vector, ...]:
    """Return orthonormal vectors spanning the input vectors' span."""
    tol = _tol(tol)
    if not vectors:
        return ()
    raw = [_finite_vector(v) for v in vectors]
    if any(len(v) != len(raw[0]) for v in raw):
        raise ValueError("all vectors must have the same dimension")
    if reorthogonalize:
        q = _orthonormalize(raw, tol)
    else:
        q = []
        for source in raw:
            v = list(source)
            for u in q:
                c = _dot(u, v)
                v = [x - c * y for x, y in zip(v, u)]
            length = _norm(v)
            if length > tol:
                q.append([x / length for x in v])
    return tuple(Vector(v) for v in q)


def orthonormal_basis(vectors: Sequence[Vector], *, tol: float = DEFAULT_TOL) -> tuple[Vector, ...]:
    """Return an orthonormal basis for the span of the supplied vectors."""
    return gram_schmidt(vectors, tol=tol)


def least_squares(A: Matrix, b: Vector, *, tol: float = DEFAULT_TOL) -> Vector:
    """Solve min_x ||Ax-b||₂ via QR-like orthonormalization of columns.

    Requires full column rank. For rank-deficient systems use pseudoinverse.
    """
    tol = _tol(tol)
    data = _finite_matrix(A)
    target = _finite_vector(b)
    m, n = len(data), len(data[0])
    if len(target) != m:
        raise ValueError("b length must equal the number of rows of A")
    cols = _columns(data)
    q = _orthonormalize(cols, tol)
    if len(q) != n:
        raise ValueError("least_squares requires full column rank; use pseudoinverse")
    # R = Q^T A, then solve upper-triangular R x = Q^T b.
    R = [[_dot(q[i], cols[j]) for j in range(n)] for i in range(n)]
    y = [_dot(q[i], target) for i in range(n)]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        residual = y[i] - math.fsum(R[i][j] * x[j] for j in range(i + 1, n))
        if abs(R[i][i]) <= tol:
            raise ValueError("matrix is numerically rank deficient")
        x[i] = residual / R[i][i]
    return Vector(x)


def condition_number(A: Matrix, *, tol: float = DEFAULT_TOL) -> float:
    """2-norm condition number from singular values; infinity if singular."""
    tol = _tol(tol)
    singular = _singular_values(A, tol)
    if not singular or singular[0] <= tol:
        return math.inf
    smallest = min(singular)
    return math.inf if smallest <= tol * singular[0] else singular[0] / smallest


def cholesky_decomposition(A: Matrix, *, tol: float = DEFAULT_TOL) -> Matrix:
    """Return lower-triangular ``L`` such that ``A = L @ L.T``.

    The input must be a finite real, symmetric positive-definite matrix.
    """
    tol = _tol(tol)
    data = _finite_matrix(A)
    size = len(data)
    if len(data[0]) != size:
        raise ValueError("Cholesky decomposition requires a square matrix")
    if any(abs(data[i][j] - data[j][i]) > tol for i in range(size) for j in range(i)):
        raise ValueError("Cholesky decomposition requires a symmetric matrix")
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            residual = data[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if residual <= tol:
                    raise ValueError("matrix must be positive definite")
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
    return Matrix(lower)


def symmetric_eigendecomposition(A: Matrix, *, tol: float = DEFAULT_TOL) -> tuple[tuple[float, ...], Matrix]:
    """Return descending eigenvalues and orthonormal eigenvectors for symmetric ``A``."""
    tol = _tol(tol)
    data = _finite_matrix(A)
    size = len(data)
    if len(data[0]) != size:
        raise ValueError("eigendecomposition requires a square matrix")
    if any(abs(data[i][j] - data[j][i]) > tol for i in range(size) for j in range(i)):
        raise ValueError("eigendecomposition requires a symmetric matrix")
    values, vectors = _jacobi_symmetric(data, tol)
    return tuple(values), Matrix([[vectors[column][row] for column in range(size)] for row in range(size)])


def _jacobi_symmetric(data: list[list[float]], tol: float) -> tuple[list[float], list[list[float]]]:
    """Eigenpairs of a real symmetric matrix using Jacobi rotations."""
    n = len(data)
    a = [row[:] for row in data]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    limit = max(1, 50 * n * n)
    for _ in range(limit):
        p, q = max(((i, j) for i in range(n) for j in range(i + 1, n)),
                   key=lambda ij: abs(a[ij[0]][ij[1]]), default=(0, 0))
        if p == q or abs(a[p][q]) <= tol:
            break
        tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
        t = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau)) if tau else 1.0
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for k in range(n):
            if k not in (p, q):
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq
    eigenvalues = [a[i][i] for i in range(n)]
    eigenvectors = [[v[row][j] for row in range(n)] for j in range(n)]
    order = sorted(range(n), key=lambda i: eigenvalues[i], reverse=True)
    return ([eigenvalues[i] for i in order], [eigenvectors[i] for i in order])


def _singular_values(A: Matrix, tol: float) -> list[float]:
    data = _finite_matrix(A)
    m, n = len(data), len(data[0])
    gram = [[math.fsum(data[k][i] * data[k][j] for k in range(m)) for j in range(n)] for i in range(n)]
    eigenvalues, _ = _jacobi_symmetric(gram, tol * tol)
    # Singular values are the square roots of the eigenvalues of A.T @ A.
    # Keep zero values: they are essential for detecting rank deficiency.
    return [math.sqrt(max(0.0, value)) for value in eigenvalues[: min(m, n)]]


def projection_matrix(A: Matrix, *, tol: float = DEFAULT_TOL) -> Matrix:
    """Orthogonal projector onto Col(A), including rank-deficient A."""
    tol = _tol(tol)
    data = _finite_matrix(A)
    q = _orthonormalize(_columns(data), tol)
    m = len(data)
    return Matrix([[math.fsum(col[i] * col[j] for col in q) for j in range(m)] for i in range(m)])



def pseudoinverse(A: Matrix, *, tol: float = DEFAULT_TOL) -> Matrix:
    """Compute the Moore-Penrose pseudoinverse using A.T @ A.

    Intended for educational and small/medium matrices.
    A full SVD is preferable for ill-conditioned matrices.
    """
    tol = _tol(tol)
    data = _finite_matrix(A)

    m, n = len(data), len(data[0])

    # Step 1: Compute the Gram matrix A.T @ A.
    gram = [
        [
            math.fsum(data[k][i] * data[k][j] for k in range(m))
            for j in range(n)
        ]
        for i in range(n)
    ]

    # Step 2: Eigen-decomposition of the symmetric Gram matrix.
    eigenvalues, eigenvectors = _jacobi_symmetric(gram, tol * tol)

    result = [[0.0 for _ in range(m)] for _ in range(n)]

    # Step 3: Calculate a numerically safer eigenvalue cutoff.
    largest_eigenvalue = max(eigenvalues, default=0.0)
    largest = math.sqrt(max(0.0, largest_eigenvalue))

    roundoff_floor = (
        math.ulp(1.0)
        * max(m, n)
        * largest_eigenvalue
    )

    eigenvalue_cutoff = max(
        (tol * largest) ** 2,
        roundoff_floor,
    )

    # Step 4: Construct the pseudoinverse.
    for lam, v in zip(eigenvalues, eigenvectors):
        if lam <= eigenvalue_cutoff:
            continue

        av = [
            math.fsum(data[i][j] * v[j] for j in range(n))
            for i in range(m)
        ]

        factor = 1.0 / lam

        for i in range(n):
            for j in range(m):
                result[i][j] += v[i] * av[j] * factor

    return Matrix(result)


moore_penrose_inverse = pseudoinverse


def solve(A: Matrix, b: Vector, *, tol: float = DEFAULT_TOL) -> Vector:
    """Solve square nonsingular Ax=b using Gauss-Jordan elimination."""
    tol = _tol(tol)
    data = _finite_matrix(A)
    rhs = _finite_vector(b)
    n = len(data)
    if len(data[0]) != n:
        raise ValueError("solve requires a square matrix")
    if len(rhs) != n:
        raise ValueError("b length must equal the matrix dimension")
    aug = [row[:] + [rhs[i]] for i, row in enumerate(data)]
    reduced, pivots = _rref(aug, tol)
    if len([p for p in pivots if p < n]) < n:
        raise ValueError("matrix is singular; system has no unique solution")
    if any(abs(reduced[i][-1]) > tol for i in range(n) if all(abs(x) <= tol for x in reduced[i][:-1])):
        raise ValueError("system is inconsistent")
    return Vector([reduced[i][-1] for i in range(n)])


@dataclass(frozen=True)
class PCAResult:
    components: Matrix          # rows are principal directions
    explained_variance: tuple[float, ...]
    explained_variance_ratio: tuple[float, ...]
    mean: Vector
    scores: Matrix


def pca(X: Matrix, n_components: int | None = None, *, tol: float = DEFAULT_TOL) -> PCAResult:
    """Principal Component Analysis using centered covariance + Jacobi eigensolver.

    X has samples in rows and features in columns. Uses sample covariance
    (denominator samples-1), and returns scores = centered_X @ components.T.
    """
    tol = _tol(tol)
    data = _finite_matrix(X)
    samples, features = len(data), len(data[0])
    if samples < 2:
        raise ValueError("PCA requires at least two samples")
    if n_components is None:
        n_components = min(samples, features)
    if isinstance(n_components, bool) or not isinstance(n_components, int) or not 1 <= n_components <= min(samples, features):
        raise ValueError("n_components must be between 1 and min(samples, features)")
    mean = [math.fsum(row[j] for row in data) / samples for j in range(features)]
    centered = [[row[j] - mean[j] for j in range(features)] for row in data]
    covariance = [[math.fsum(row[i] * row[j] for row in centered) / (samples - 1)
                   for j in range(features)] for i in range(features)]
    values, vectors = _jacobi_symmetric(covariance, tol)
    values = [max(0.0, x) for x in values]
    total = math.fsum(values)
    selected_values = values[:n_components]
    selected_vectors = vectors[:n_components]
    components = Matrix(selected_vectors)
    scores = Matrix([[math.fsum(centered[i][j] * selected_vectors[k][j]
                                for j in range(features)) for k in range(n_components)]
                      for i in range(samples)])
    ratios = tuple((x / total if total > tol else 0.0) for x in selected_values)
    return PCAResult(components, tuple(selected_values), ratios, Vector(mean), scores)
