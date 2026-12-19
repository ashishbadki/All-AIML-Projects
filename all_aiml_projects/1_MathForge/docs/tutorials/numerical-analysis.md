# Numerical analysis

This module provides small utilities for reasoning about approximation error and convergence.

```python
from mathforge.numerical_analysis import absolute_error, relative_error, richardson_extrapolation

print(absolute_error(3.14, 3.14159))
print(relative_error(3.14, 3.14159))
print(richardson_extrapolation(0.75, 0.6875, order=2))
```

`absolute_error` is \(|\hat{x}-x|\); `relative_error` divides that difference by the exact value and therefore cannot use zero as the exact denominator. Richardson extrapolation combines two estimates under an assumed error order—verify that assumption for the numerical method being improved.
