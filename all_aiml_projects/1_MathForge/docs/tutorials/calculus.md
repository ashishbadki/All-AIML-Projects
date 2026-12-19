# Calculus

The calculus module combines finite differences, quadrature, limits, and a small symbolic expression system.

```python
from mathforge.calculus.calculus import derivative, integrate

print(derivative(lambda x: x**2, 3.0))
print(round(integrate(lambda x: x**2, 0.0, 1.0), 12))
```

```text
6.0
0.333333333333
```

Central differences approximate \(f'(x)\) from nearby function evaluations, while Simpson integration approximates \(\int_a^b f(x)\,dx\) with parabolic segments. Smaller finite-difference steps are not always better because rounding error competes with truncation error. See the API reference for exception types and adaptive/infinite-interval methods.
