# Vector API — MathForge

`mathforge.linalg.vectors.Vector` is a dependency-free, immutable-by-interface
representation of a finite-dimensional numeric vector. The implementation
uses Python's standard library and does not depend on NumPy, SciPy, or
scikit-learn.

## Import

```python
from mathforge.linalg.vectors import Vector
```

## Creating vectors

The constructor accepts a non-empty `list` or `tuple` containing integers
and floats. Booleans and non-numeric values are rejected. The input values
are copied into an internal tuple.

```python
a = Vector([3, 4])
b = Vector((1, 2))

print(a.values)      # (3, 4)
print(a.dimension)   # 2
print(len(a))        # 2
```

The `values` property returns a tuple, so callers cannot assign to an
individual component.

## Arithmetic

For equal-dimensional vectors `a` and `b`:

| Operation | Method | Operator | Definition |
|---|---|---|---|
| Addition | `a.add(b)` | `a + b` | `(a + b)i = ai + bi` |
| Subtraction | `a.subtract(b)` | `a - b` | `(a - b)i = ai - bi` |
| Scalar multiplication | `a.multiply(c)` | `a * c`, `c * a` | `(ca)i = c ai` |
| Scalar division | `a.divide(c)` | `a / c` | `(a/c)i = ai/c` |
| Dot product | `a.dot(b)` | `a @ b` | `a · b = Σ ai bi` |

Vector-vector operations require matching dimensions. Scalar operations reject
booleans and non-numeric values. Division by zero raises `ZeroDivisionError`.
Operations return new vectors and do not mutate their inputs.

```python
a = Vector([2, 3])
b = Vector([4, 5])

print(a + b)  # Vector([6, 8])
print(a @ b)  # 23
print(3 * a)  # Vector([6, 9])
print(b / 2)  # Vector([2.0, 2.5])
```

## Norms

A norm measures the size of a vector.

### L2 norm (Euclidean norm)

\[
\|v\|_2 = \sqrt{\sum_i v_i^2}
\]

```python
Vector([3, 4]).magnitude()  # 5.0
```

The implementation scales values before squaring to reduce avoidable
intermediate overflow and underflow.

### L1 norm (Manhattan norm)

\[
\|v\|_1 = \sum_i |v_i|
\]

```python
Vector([-3, 4]).l1_norm()  # 7.0
```

### L-infinity norm (maximum norm)

\[
\|v\|_\infty = \max_i |v_i|
\]

```python
Vector([-3, 4, -2]).linf_norm()  # 4.0
```

## Normalization

Normalization converts a non-zero vector into a unit vector without changing
its direction:

\[
\hat{v} = \frac{v}{\|v\|_2}
\]

```python
unit = Vector([3, 4]).normalize()
print(unit.values)      # (0.6, 0.8)
print(unit.magnitude()) # approximately 1.0
```

A zero vector or a vector containing NaN/infinity cannot be normalized and
raises `ValueError`.

## Distance metrics

For equal-dimensional vectors `a` and `b`:

### Euclidean distance

\[
d_2(a,b) = \sqrt{\sum_i (a_i-b_i)^2}
\]

```python
Vector([1, 2]).euclidean_distance(Vector([4, 6]))  # 5.0
```

The implementation uses `math.hypot` to avoid explicitly squaring large
coordinate differences.

### Manhattan distance

\[
d_1(a,b) = \sum_i |a_i-b_i|
\]

```python
Vector([1, 2]).manhattan_distance(Vector([4, 6]))  # 7.0
```

## Similarity and geometric relationships

### Cosine similarity

\[
\operatorname{cos}(\theta) =
\frac{a \cdot b}{\|a\|_2\|b\|_2}
\]

The result is theoretically between -1 and 1. It measures orientation rather
than vector magnitude. A zero vector makes cosine similarity undefined and
raises `ValueError`. Non-finite components result in NaN.

```python
Vector([1, 2]).cosine_similarity(Vector([2, 4]))  # approximately 1.0
```

### Orthogonality

Two vectors are orthogonal when their dot product is zero:

\[
a \cdot b = 0
\]

`is_orthogonal()` uses an absolute floating-point tolerance of `1e-9`.

```python
Vector([1, 2]).is_orthogonal(Vector([2, -1]))  # True
```

### Vector projection

The projection of `a` onto a non-zero vector `b` is:

\[
\operatorname{proj}_b(a) =
\frac{a \cdot b}{b \cdot b}b
\]

```python
Vector([4, 3]).projection_onto(Vector([5, 0]))
# Vector([4.0, 0.0])
```

Projecting onto a zero vector raises `ValueError`.

## Exceptions and input behavior

- `TypeError`: invalid constructor values, vector operands, or scalar types.
- `ValueError`: empty vectors, mismatched dimensions, zero-vector
  normalization/cosine similarity, or invalid projection inputs.
- `ZeroDivisionError`: division by a zero scalar.
- NaN and infinity are accepted by the constructor. Their behavior depends
  on the operation; use finite values for ordinary geometric calculations.

## Complexity

Let `n` be the vector dimension.

| Operation | Time | Auxiliary space |
|---|---:|---:|
| Construction | O(n) | O(n) |
| Addition / subtraction | O(n) | O(n) |
| Scalar multiplication / division | O(n) | O(n) |
| Dot product | O(n) | O(1) |
| L1 / L-infinity norm | O(n) | O(1) |
| L2 norm | O(n) | O(1) |
| Normalization | O(n) | O(n) |
| Euclidean / Manhattan distance | O(n) | O(1) to O(n), implementation-dependent |
| Cosine similarity | O(n) | O(n) |
| Orthogonality | O(n) | O(1) |
| Projection | O(n) | O(n) |

## Running the tests

From the MathForge project root, with the development environment activated:

```powershell
python -m pytest tests/unit/test_vectors.py -v
```

The test module includes deterministic examples, validation and edge-case
checks, plus Hypothesis property-based tests. Hypothesis generates many
inputs to check general mathematical properties rather than only a fixed
set of examples.
