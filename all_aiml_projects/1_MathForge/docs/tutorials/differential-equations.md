# Differential equations

The ODE solvers integrate initial-value problems of the form \(y'=f(t,y)\), \(y(t_0)=y_0\). They accept a scalar state or a sequence state and return an `ODESolution` containing sampled times and values.

```python
from mathforge.differential_equations import runge_kutta4

solution = runge_kutta4(lambda t, y: y, 0.0, 1.0, 1.0, 0.1)
print(solution.values[-1])
```

The value is an approximation to \(e\). Euler, improved Euler, midpoint, and RK4 take a fixed step. `adaptive_runge_kutta` uses step doubling and an error tolerance; it is explicit and not intended for stiff systems.
