# Mathematical conventions

MathForge works with Python `int` and `float` inputs in its core numerical types. Most algorithms that require numerical stability reject non-finite values; `Vector` construction itself preserves `NaN` and infinity so their operation-specific behavior can be observed.

Vectors are column-like mathematical objects represented by one-dimensional component tuples. Matrices use rows first: `Matrix([[1, 2], [3, 4]])` has shape `(2, 2)`. The `@` operator is used for vector dot products and matrix products.

\[
(A B)_{ij} = \sum_k A_{ik}B_{kj}, \qquad
\lVert v\rVert_2 = \sqrt{\sum_i v_i^2}.
\]

Floating-point arithmetic is approximate. Equality of computed matrices is usually a tolerance question; use `Matrix.is_close` where appropriate. Review [errors and validation](error-handling.md) before treating a numerical result as exact.
