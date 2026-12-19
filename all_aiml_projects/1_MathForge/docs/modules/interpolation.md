# Interpolation

`mathforge.interpolation` supports piecewise linear interpolation, Lagrange and Newton polynomial interpolation, divided-difference coefficients, and a natural `CubicSpline`.

The supplied x-coordinates must be valid distinct data points. `linear_interpolate` and `CubicSpline.evaluate` make extrapolation a caller choice through `raise`, `clamp`, or `linear` policies where supported. Polynomial forms exactly reproduce their nodes but can oscillate and amplify rounding error at high degree.

Use the [interpolation tutorial](../tutorials/interpolation.md) for a spline workflow and the [API reference](../api/interpolation.md) for exact behavior.
