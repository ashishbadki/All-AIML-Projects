# Linear algebra

`mathforge.linalg` exports `Vector`, `Matrix`, `solve`, `least_squares`, `pseudoinverse`, `condition_number`, `cholesky_decomposition`, and `symmetric_eigendecomposition`.

`Vector` is immutable-by-interface and supports arithmetic, dot products, norms, distances, cosine similarity, orthogonality, and projection. `Matrix` supports construction, arithmetic, transpose, products, elimination, inverse, factorization, symmetric eigensystems, and a reduced SVD.

The advanced module also implements bases, spaces, Gram–Schmidt, projections, PCA, linear-system solving, least squares, and a Moore–Penrose pseudoinverse alias. Most factorization routines require finite entries; solve requires a square nonsingular matrix. Cholesky requires positive definiteness and the eigensolver requires a real symmetric matrix.

For numerical limits, see [matrices](../tutorials/matrices.md) and [numerical limitations](../mathematics.md). For complete member documentation, see [linear algebra API](../api/linalg.md).
