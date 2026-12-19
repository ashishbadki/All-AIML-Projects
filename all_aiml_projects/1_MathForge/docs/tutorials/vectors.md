# Vectors

A vector stores a non-empty list or tuple of numeric components and exposes an immutable tuple through `.values`.

\[
a \cdot b = \sum_i a_i b_i, \qquad \operatorname{proj}_b(a)=\frac{a\cdot b}{b\cdot b}b.
\]

```python
from mathforge.linalg import Vector

a = Vector([4, 3])
b = Vector([5, 0])
print(a.magnitude())
print(a.projection_onto(b).values)
```

```text
5.0
(4.0, 0.0)
```

Use equal dimensions for binary vector operations. `normalize`, cosine similarity, and projection have undefined zero-vector cases and raise `ValueError`. `Vector` accepts `NaN` and infinity at construction, but finite inputs are appropriate for ordinary geometry.
