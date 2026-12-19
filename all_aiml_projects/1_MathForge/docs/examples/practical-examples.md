# Practical examples

## Fit a line by least squares

```python
from mathforge.linalg import Matrix, Vector, least_squares

# y = c0 + c1*x for x = 0, 1, 2 and y = 1, 3, 5
design = Matrix([[1, 0], [1, 1], [1, 2]])
observations = Vector([1, 3, 5])
coefficients = least_squares(design, observations)
print(coefficients.values)
```

```text
(1.0, 2.0)
```

`least_squares` rejects rank-deficient designs; it does not silently choose one of multiple coefficient vectors.

## Compress bytes and check the round trip

```python
from mathforge.information_theory.compression import rle_compress, rle_decompress

original = b"aaabbbbbcccc"
compressed = rle_compress(original)
assert rle_decompress(compressed) == original
print(len(original), len(compressed))
```

Compressed size is data dependent: run-length encoding is beneficial only when the byte pattern has runs worth encoding.

## Solve a scalar initial-value problem

```python
from mathforge.differential_equations import runge_kutta4

solution = runge_kutta4(lambda time, value: value, 0, 1, 1, 0.1)
print(solution.times[-1], solution.values[-1])
```

The final value approximates `math.e`; reduce the fixed step to reduce the RK4 discretization error for this smooth problem.
