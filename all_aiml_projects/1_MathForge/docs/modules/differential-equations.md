# Differential equations

`mathforge.differential_equations` exports fixed-step Euler, improved Euler, midpoint, fourth-order Runge–Kutta, adaptive Runge–Kutta, and `ODESolution`. The dedicated package is the recommended API for initial-value problems; similarly named legacy solvers also exist under optimization numerical methods.

All methods integrate forward or backward over a finite interval using a supplied RHS callable. Explicit methods are not a replacement for stiffness-aware implicit solvers. Read [the tutorial](../tutorials/differential-equations.md) and [API reference](../api/differential-equations.md) before choosing a step or tolerance.
