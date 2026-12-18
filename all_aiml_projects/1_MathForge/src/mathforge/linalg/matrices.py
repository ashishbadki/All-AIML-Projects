
"""Pure-Python matrix operations for MathForge.

Storage:
    Immutable tuple-of-tuples.

Numerical algorithms:
    - Partial-pivoting Gaussian elimination
    - Gauss-Jordan elimination
    - Doolittle LU decomposition with pivoting
    - Householder QR decomposition
    - Jacobi eigendecomposition for real symmetric matrices
    - SVD through the eigendecomposition of A.T @ A

No NumPy, SciPy, or scikit-learn is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


class Matrix:
    """Represent a non-empty rectangular numeric matrix."""

    DEFAULT_TOLERANCE = 1e-12

    def __init__(self, values: Sequence[Sequence[int | float]]) -> None:
        if not isinstance(values, (list, tuple)):
            raise TypeError("Matrix values must be a list or tuple.")

        if not values:
            raise ValueError("A matrix cannot be empty.")

        if not isinstance(values[0], (list, tuple)):
            raise TypeError("Each matrix row must be a list or tuple.")

        if not values[0]:
            raise ValueError("Matrix rows cannot be empty.")

        columns = len(values[0])
        validated = []

        for row in values:
            if not isinstance(row, (list, tuple)):
                raise TypeError("Each matrix row must be a list or tuple.")

            if len(row) != columns:
                raise ValueError("All rows must have equal lengths.")

            validated_row = []

            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("Matrix elements must be integers or floats.")

                validated_row.append(value)

            validated.append(tuple(validated_row))

        self._values = tuple(validated)

    # 1. CONSTRUCTION, SHAPE AND ACCESS

    @property
    def values(self) -> tuple:
        return self._values

    @property
    def rows(self) -> int:
        return len(self._values)

    @property
    def columns(self) -> int:
        return len(self._values[0])

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    def __len__(self) -> int:
        return self.rows

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Exactly two indices are required.")

            i, j = key

            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError("Row index must be an integer.")

            if isinstance(j, bool) or not isinstance(j, int):
                raise TypeError("Column index must be an integer.")

            return self._values[i][j]

        if isinstance(key, bool) or not isinstance(key, int):
            raise TypeError("Index must be an integer or an index pair.")

        return self._values[key]

    def __repr__(self) -> str:
        return f"Matrix({[list(row) for row in self._values]})"

    def __str__(self) -> str:
        return "\n".join(
            "[" + "  ".join(map(str, row)) + "]"
            for row in self._values
        )

    
    # INTERNAL HELPERS

    @staticmethod
    def _validate_tolerance(tol: float) -> None:
        if isinstance(tol, bool) or not isinstance(tol, (int, float)):
            raise TypeError("Tolerance must be numeric.")

        if not math.isfinite(tol) or tol <= 0:
            raise ValueError("Tolerance must be finite and positive.")

    @staticmethod
    def _validate_scalar(scalar) -> None:
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
            raise TypeError("Scalar must be an integer or float.")

    def _require_square(self) -> None:
        if self.rows != self.columns:
            raise ValueError("Operation requires a square matrix.")

    def _require_finite(self) -> None:
        if not all(math.isfinite(float(x)) for row in self._values for x in row):
            raise ValueError("Operation requires finite matrix elements.")

    def _to_list(self) -> list[list[float]]:
        return [[float(x) for x in row] for row in self._values]

    @staticmethod
    def _identity_list(n: int) -> list[list[float]]:
        return [
            [1.0 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]

    @staticmethod
    def _matmul_lists(a, b):
        m, n, p = len(a), len(b), len(b[0])

        return [
            [
                math.fsum(a[i][k] * b[k][j] for k in range(n))
                for j in range(p)
            ]
            for i in range(m)
        ]

    
    # 2. MATRIX ADDITION

    def add(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Matrix addition requires another Matrix.")

        if self.shape != other.shape:
            raise ValueError("Matrices must have identical shapes.")

        return Matrix([
            [
                self[i, j] + other[i, j]
                for j in range(self.columns)
            ]
            for i in range(self.rows)
        ])

    
    # 3. MATRIX SUBTRACTION

    def subtract(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Matrix subtraction requires another Matrix.")

        if self.shape != other.shape:
            raise ValueError("Matrices must have identical shapes.")

        return Matrix([
            [
                self[i, j] - other[i, j]
                for j in range(self.columns)
            ]
            for i in range(self.rows)
        ])

   
    # 4. SCALAR MULTIPLICATION

    def multiply_scalar(self, scalar: float) -> Matrix:
        self._validate_scalar(scalar)

        return Matrix([
            [value * scalar for value in row]
            for row in self._values
        ])

  
    # 5. SCALAR DIVISION

    def divide_scalar(self, scalar: float) -> Matrix:
        self._validate_scalar(scalar)

        if scalar == 0:
            raise ZeroDivisionError("Cannot divide a matrix by zero.")

        return Matrix([
            [value / scalar for value in row]
            for row in self._values
        ])


    # 6. TRANSPOSE

    def transpose(self) -> Matrix:
        return Matrix([
            [self[i, j] for i in range(self.rows)]
            for j in range(self.columns)
        ])

    @property
    def T(self) -> Matrix:
        return self.transpose()

    # 7. MATRIX MULTIPLICATION

    def matmul(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Matrix multiplication requires another Matrix.")

        if self.columns != other.rows:
            raise ValueError("Incompatible dimensions for multiplication.")

        return Matrix([
            [
                math.fsum(
                    self[i, k] * other[k, j]
                    for k in range(self.columns)
                )
                for j in range(other.columns)
            ]
            for i in range(self.rows)
        ])

    
    # 8. MATRIX-VECTOR MULTIPLICATION

    def matmul_vector(self, vector):
        from mathforge.linalg.vectors import Vector

        if not isinstance(vector, Vector):
            raise TypeError("Expected a Vector instance.")

        if self.columns != vector.dimension:
            raise ValueError("Matrix columns must match vector dimension.")

        return Vector([
            math.fsum(
                self[i, j] * vector.values[j]
                for j in range(self.columns)
            )
            for i in range(self.rows)
        ])

    # 9. TRACE

    def trace(self) -> int | float:
        self._require_square()

        return math.fsum(self[i, i] for i in range(self.rows))

 
    # 10. IDENTITY MATRIX

    @classmethod
    def identity(cls, n: int) -> Matrix:
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("Dimension must be an integer.")

        if n <= 0:
            raise ValueError("Dimension must be positive.")

        return cls(cls._identity_list(n))

   
    # 11. ZERO MATRIX

    @classmethod
    def zeros(cls, rows: int, columns: int) -> Matrix:
        for dimension in (rows, columns):
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise TypeError("Dimensions must be integers.")

            if dimension <= 0:
                raise ValueError("Dimensions must be positive.")

        return cls([
            [0 for _ in range(columns)]
            for _ in range(rows)
        ])

  
    # 12. GAUSSIAN ELIMINATION HELPER

    @staticmethod
    def _forward_elimination(data, tol):
        """Return echelon data, pivot columns and swap count."""

        a = [row[:] for row in data]
        m, n = len(a), len(a[0])

        pivot_row = 0
        pivots = []
        swaps = 0

        for col in range(n):
            if pivot_row >= m:
                break

            best = max(
                range(pivot_row, m),
                key=lambda r: abs(a[r][col])
            )

            if abs(a[best][col]) <= tol:
                continue

            if best != pivot_row:
                a[pivot_row], a[best] = a[best], a[pivot_row]
                swaps += 1

            pivot = a[pivot_row][col]

            for r in range(pivot_row + 1, m):
                factor = a[r][col] / pivot

                a[r][col] = 0.0

                for c in range(col + 1, n):
                    a[r][c] -= factor * a[pivot_row][c]

            pivots.append(col)
            pivot_row += 1

        for row in a:
            for j, value in enumerate(row):
                if abs(value) <= tol:
                    row[j] = 0.0

        return a, pivots, swaps

    # 13. DETERMINANT

    def determinant(self, tol: float = DEFAULT_TOLERANCE) -> float:
        self._require_square()
        self._require_finite()
        self._validate_tolerance(tol)

        a, pivots, swaps = self._forward_elimination(
            self._to_list(), tol
        )

        if len(pivots) < self.rows:
            return 0.0

        result = -1.0 if swaps % 2 else 1.0

        for i in range(self.rows):
            result *= a[i][i]

        return result

    # 14. MATRIX INVERSE
  

    def inverse(self, tol: float = DEFAULT_TOLERANCE) -> Matrix:
        self._require_square()
        self._require_finite()
        self._validate_tolerance(tol)

        n = self.rows
        a = self._to_list()
        inverse = self._identity_list(n)

        for col in range(n):
            pivot_row = max(
                range(col, n),
                key=lambda r: abs(a[r][col])
            )

            if abs(a[pivot_row][col]) <= tol:
                raise ValueError("Matrix is singular at the given tolerance.")

            if pivot_row != col:
                a[col], a[pivot_row] = a[pivot_row], a[col]
                inverse[col], inverse[pivot_row] = (
                    inverse[pivot_row], inverse[col]
                )

            pivot = a[col][col]

            a[col] = [x / pivot for x in a[col]]
            inverse[col] = [x / pivot for x in inverse[col]]

            for r in range(n):
                if r == col:
                    continue

                factor = a[r][col]

                for j in range(n):
                    a[r][j] -= factor * a[col][j]
                    inverse[r][j] -= factor * inverse[col][j]

        return Matrix(inverse)


    # 15. MATRIX RANK

    def rank(self, tol: float = DEFAULT_TOLERANCE) -> int:
        self._require_finite()
        self._validate_tolerance(tol)

        _, pivots, _ = self._forward_elimination(
            self._to_list(), tol
        )

        return len(pivots)


    # 16. REDUCED ROW ECHELON FORM
  

    def rref(self, tol: float = DEFAULT_TOLERANCE) -> Matrix:
        self._require_finite()
        self._validate_tolerance(tol)

        a = self._to_list()
        m, n = self.shape
        pivot_row = 0

        for col in range(n):
            if pivot_row >= m:
                break

            best = max(
                range(pivot_row, m),
                key=lambda r: abs(a[r][col])
            )

            if abs(a[best][col]) <= tol:
                continue

            a[pivot_row], a[best] = a[best], a[pivot_row]

            pivot = a[pivot_row][col]
            a[pivot_row] = [x / pivot for x in a[pivot_row]]

            for r in range(m):
                if r == pivot_row:
                    continue

                factor = a[r][col]

                a[r] = [
                    a[r][j] - factor * a[pivot_row][j]
                    for j in range(n)
                ]

            pivot_row += 1

        for row in a:
            for j in range(n):
                if abs(row[j]) <= tol:
                    row[j] = 0.0

        return Matrix(a)

  
    # 17. ROW ECHELON FORM

    def echelon_form(self, tol: float = DEFAULT_TOLERANCE) -> Matrix:
        self._require_finite()
        self._validate_tolerance(tol)

        result, _, _ = self._forward_elimination(
            self._to_list(), tol
        )

        return Matrix(result)


    # 18. LU DECOMPOSITION

    def lu_decomposition(
        self, tol: float = DEFAULT_TOLERANCE
    ) -> tuple[Matrix, Matrix, Matrix]:
        """Return P, L, U satisfying P @ A = L @ U."""

        self._require_square()
        self._require_finite()
        self._validate_tolerance(tol)

        n = self.rows
        a = self._to_list()
        p = self._identity_list(n)
        l = self._identity_list(n)
        u = [row[:] for row in a]

        for col in range(n):
            pivot_row = max(
                range(col, n),
                key=lambda r: abs(u[r][col])
            )

            if abs(u[pivot_row][col]) <= tol:
                raise ValueError("LU decomposition requires nonsingular matrix.")

            if pivot_row != col:
                u[col], u[pivot_row] = u[pivot_row], u[col]
                p[col], p[pivot_row] = p[pivot_row], p[col]

                for j in range(col):
                    l[col][j], l[pivot_row][j] = (
                        l[pivot_row][j], l[col][j]
                    )

            for r in range(col + 1, n):
                factor = u[r][col] / u[col][col]
                l[r][col] = factor

                for j in range(col, n):
                    u[r][j] -= factor * u[col][j]

        return Matrix(p), Matrix(l), Matrix(u)

    
    # 19. QR DECOMPOSITION — HOUSEHOLDER
 

    def qr_decomposition(
        self, tol: float = DEFAULT_TOLERANCE
    ) -> tuple[Matrix, Matrix]:
        """Return reduced Q and R using Householder reflections."""

        self._require_finite()
        self._validate_tolerance(tol)

        a = self._to_list()
        m, n = self.shape
        k = min(m, n)
        q = self._identity_list(m)

        for col in range(k):
            x = [a[r][col] for r in range(col, m)]
            norm_x = math.hypot(*x)

            if norm_x <= tol:
                continue

            alpha = -math.copysign(norm_x, x[0])
            v = x[:]
            v[0] -= alpha

            norm_v = math.hypot(*v)

            if norm_v <= tol:
                continue

            v = [value / norm_v for value in v]

            for j in range(col, n):
                dot = 2.0 * math.fsum(
                    v[i] * a[col + i][j]
                    for i in range(len(v))
                )

                for i in range(len(v)):
                    a[col + i][j] -= dot * v[i]

            for i in range(m):
                dot = 2.0 * math.fsum(
                    q[i][col + j] * v[j]
                    for j in range(len(v))
                )

                for j in range(len(v)):
                    q[i][col + j] -= dot * v[j]

        q_reduced = [
            [q[i][j] for j in range(k)]
            for i in range(m)
        ]

        r_reduced = [
            [a[i][j] for j in range(n)]
            for i in range(k)
        ]

        for row in r_reduced:
            for j, value in enumerate(row):
                if abs(value) <= tol:
                    row[j] = 0.0

        return Matrix(q_reduced), Matrix(r_reduced)


    # 20. SYMMETRIC JACOBI EIGENSOLVER
  

    def _jacobi_eigensystem(
        self,
        tol: float = DEFAULT_TOLERANCE,
        max_iterations: int = 10000
    ):
        """Return eigenvalues and eigenvectors for a real symmetric matrix."""

        self._require_square()
        self._require_finite()
        self._validate_tolerance(tol)

        n = self.rows
        a = self._to_list()
        v = self._identity_list(n)

        for i in range(n):
            for j in range(i + 1, n):
                if not math.isclose(
                    a[i][j], a[j][i], rel_tol=tol, abs_tol=tol
                ):
                    raise ValueError(
                        "Jacobi eigensolver supports symmetric matrices only."
                    )

                a[i][j] = a[j][i] = (a[i][j] + a[j][i]) / 2.0

        converged = False

        for _ in range(max_iterations):
            p, q = max(
                (
                    (i, j)
                    for i in range(n)
                    for j in range(i + 1, n)
                ),
                key=lambda pair: abs(a[pair[0]][pair[1]]),
                default=(0, 0)
            )

            if n == 1 or abs(a[p][q]) <= tol:
                converged = True
                break

            tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])

            t = math.copysign(
                1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)),
                tau
            )

            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c

            app, aqq, apq = a[p][p], a[q][q], a[p][q]

            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = a[q][p] = 0.0

            for k in range(n):
                if k != p and k != q:
                    akp, akq = a[k][p], a[k][q]

                    a[k][p] = a[p][k] = c * akp - s * akq
                    a[k][q] = a[q][k] = s * akp + c * akq

                vkp, vkq = v[k][p], v[k][q]

                v[k][p] = c * vkp - s * vkq
                v[k][q] = s * vkp + c * vkq

        if not converged:
            raise ArithmeticError("Jacobi eigensolver did not converge.")

        order = sorted(range(n), key=lambda i: a[i][i], reverse=True)

        eigenvalues = [a[i][i] for i in order]
        eigenvectors = [
            [v[r][i] for i in order]
            for r in range(n)
        ]

        return eigenvalues, eigenvectors


    # 21. EIGENVALUES
    def eigenvalues(
        self,
        tol: float = DEFAULT_TOLERANCE,
        max_iterations: int = 10000
    ) -> list[float]:
        """Return real eigenvalues of a real symmetric matrix."""

        values, _ = self._jacobi_eigensystem(tol, max_iterations)
        return values


    # 22. EIGENVECTORS

    def eigenvectors(
        self,
        tol: float = DEFAULT_TOLERANCE,
        max_iterations: int = 10000
    ) -> Matrix:
        """Return normalized eigenvectors as columns.

        Columns correspond to eigenvalues in descending order.
        """

        _, vectors = self._jacobi_eigensystem(tol, max_iterations)
        return Matrix(vectors)

    
    # 23. SINGULAR VALUE DECOMPOSITION
    def svd(
        self, tol: float = DEFAULT_TOLERANCE
    ) -> tuple[Matrix, Matrix, Matrix]:
        """Return reduced U, Sigma and Vt.

        Uses A.T @ A. This is educational and can lose accuracy
        for ill-conditioned matrices. It is not a production
        replacement for bidiagonalization-based SVD.
        """

        self._require_finite()
        self._validate_tolerance(tol)

        m, n = self.shape
        k = min(m, n)

        gram = self.transpose().matmul(self)

        eigenvalues, v_full = gram._jacobi_eigensystem(tol)

        singular_values = [
            math.sqrt(max(0.0, value))
            for value in eigenvalues[:k]
        ]

        v = [
            [v_full[i][j] for j in range(k)]
            for i in range(n)
        ]

        
        u_columns: list[list[float]] = []

        for j, sigma in enumerate(singular_values):
            if sigma > tol:
                current_column: list[float] = [
                    math.fsum(
                        self[i, r] * v[r][j]
                        for r in range(n)
                    ) / sigma
                    for i in range(m)
                ]

            else:
                # Construct a vector orthogonal to previous columns.
                candidate_column: list[float] | None = None

                for candidate_index in range(m):
                    candidate = [
                        1.0 if i == candidate_index else 0.0
                        for i in range(m)
                    ]

                    for previous in u_columns:
                        dot = math.fsum(
                            candidate[i] * previous[i]
                            for i in range(m)
                        )

                        candidate = [
                            candidate[i] - dot * previous[i]
                            for i in range(m)
                        ]

                    norm = math.hypot(*candidate)

                    if norm > tol:
                        candidate_column = [
                            x / norm for x in candidate
                        ]
                        break

                if candidate_column is None:
                    raise ArithmeticError(
                        "Could not construct orthogonal U."
                    )

                current_column = candidate_column

            # Re-orthogonalize to control numerical drift.
            for previous in u_columns:
                dot = math.fsum(
                    current_column[i] * previous[i]
                    for i in range(m)
                )

                current_column = [
                    current_column[i] - dot * previous[i]
                    for i in range(m)
                ]

            norm = math.hypot(*current_column)

            if norm <= tol:
                raise ArithmeticError(
                    "SVD produced a degenerate U column."
                )

            current_column = [
                x / norm for x in current_column
            ]

            # IMPORTANT: append once for every singular value.
            u_columns.append(current_column)

        u = [
            [u_columns[j][i] for j in range(k)]
            for i in range(m)
        ]


        sigma_matrix = [
            [
                singular_values[i] if i == j else 0.0
                for j in range(k)
            ]
            for i in range(k)
        ]

        vt = [
            [v[j][i] for i in range(n)]
            for j in range(k)
        ]

        return Matrix(u), Matrix(sigma_matrix), Matrix(vt)


    # 24–29. OPERATOR OVERLOADING

    def __add__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.add(other)

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.subtract(other)

    def __mul__(self, scalar):
        if isinstance(scalar, Matrix):
            return NotImplemented
        return self.multiply_scalar(scalar)

    def __rmul__(self, scalar):
        return self.multiply_scalar(scalar)

    def __truediv__(self, scalar):
        return self.divide_scalar(scalar)

    def __matmul__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.matmul(other)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented

        return self.shape == other.shape and self.values == other.values

    def is_close(self, other, *, rel_tol=1e-8, abs_tol=0.0):
        """Check whether two matrices are approximately equal."""

        if not isinstance(other, Matrix):
            return False

        if self.shape != other.shape:
            return False

        if (
            isinstance(rel_tol, bool)
            or not isinstance(rel_tol, (int, float))
            or not math.isfinite(rel_tol)
            or rel_tol < 0
        ):
            raise ValueError("rel_tol must be a finite non-negative number")

        if (
            isinstance(abs_tol, bool)
            or not isinstance(abs_tol, (int, float))
            or not math.isfinite(abs_tol)
            or abs_tol < 0
        ):
            raise ValueError("abs_tol must be a finite non-negative number")

        for i in range(self.rows):
            for j in range(self.columns):
                if not math.isclose(
                    self[i][j],
                    other[i][j],
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                ):
                    return False

        return True