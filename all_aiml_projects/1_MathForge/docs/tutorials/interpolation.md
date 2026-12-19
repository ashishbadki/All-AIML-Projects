# Interpolation

Interpolation estimates a value between known points. Linear interpolation uses the line through a neighboring pair; a natural cubic spline joins cubic segments with smooth first and second derivatives.

```python
from mathforge.interpolation import CubicSpline, linear_interpolate

print(linear_interpolate([0, 2], [0, 4], 1))
spline = CubicSpline.fit([0, 1, 2], [0, 1, 0])
print(spline.evaluate(1.0))
```

```text
2.0
1.0
```

The default extrapolation policy for linear interpolation and spline evaluation is `raise`. High-degree polynomial interpolation can be ill-conditioned; a spline is often the safer choice for many points.
