# Matrices

`Matrix` represents a non-empty rectangular array. Matrix multiplication requires the left column count to equal the right row count.

```python
from mathforge.linalg import Matrix

A = Matrix([[1, 2], [3, 4]])
B = Matrix([[2, 0], [1, 2]])
print((A @ B).values)
print(A.determinant())
```

```text
((4.0, 4.0), (10.0, 8.0))
-2.0
```

The class provides elimination-based determinant, inverse, rank, RREF, LU and QR operations. Eigenvalues/eigenvectors use a Jacobi method for real symmetric matrices only. The educational SVD is based on \(A^T A\), so it can lose relative accuracy for severely ill-conditioned matrices.
