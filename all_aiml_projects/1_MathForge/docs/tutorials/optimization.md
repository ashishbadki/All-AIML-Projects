# Optimization and roots

Root finding solves \(f(x)=0\); optimization searches for a point with a small objective value. Both can fail to converge for unsuitable functions or parameters.

```python
from mathforge.optimization import bisection, gradient_descent

root = bisection(lambda x: x * x - 2, 1.0, 2.0)
result = gradient_descent(
    lambda point: (point[0] - 3) ** 2,
    lambda point: [2 * (point[0] - 3)],
    [0.0],
)
print(root.root)
print(result.point)
```

`bisection` requires a bracket with a sign change. Gradient methods require a callable objective and a compatible gradient. The module also includes secant/Newton methods, Adam, BFGS, constrained methods, and iterative linear-system solvers; inspect their specific preconditions in the reference.
