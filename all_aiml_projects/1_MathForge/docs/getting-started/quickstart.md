# Quickstart

This example solves \(Ax=b\) with the documented linear-algebra entry point.

```python
from mathforge.linalg import Matrix, Vector, solve

A = Matrix([[2, 1], [1, 3]])
b = Vector([5, 6])
x = solve(A, b)

print(x.values)
print(A.matmul_vector(x).euclidean_distance(b) < 1e-12)
```

```text
(1.8, 1.4)
True
```

`solve` expects a finite, square, nonsingular `Matrix` and a `Vector` with the same dimension. It raises `ValueError` when there is no unique solution.

For a least-squares problem, use `least_squares`; for a singular or rectangular matrix, inspect [linear algebra](../modules/linear-algebra.md) before selecting an algorithm.
