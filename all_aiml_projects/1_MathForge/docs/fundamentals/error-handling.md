# Errors and validation

MathForge checks argument types, dimensions, finiteness, and domain rules at the public boundary. Standard `TypeError`, `ValueError`, `ZeroDivisionError`, and `ArithmeticError` occur in the linear-algebra and utility modules. Some domains define more specific errors, for example root finding and calculus.

```python
from mathforge.linalg import Vector

try:
    Vector([1, 2]).add(Vector([1, 2, 3]))
except ValueError as error:
    print(error)
```

Do not suppress an error and reuse an invalid intermediate result. Instead, check the documented preconditions: dimensions for linear algebra, positive counts/tolerances where required, probability bounds, and convergence assumptions for iterative algorithms.

An algorithm returning a result does not prove that a modeling assumption is true. Statistical inference, interpolation, and iterative solvers require caller judgment in addition to input validation.
