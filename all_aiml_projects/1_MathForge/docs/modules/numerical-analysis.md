# Numerical analysis

`mathforge.numerical_analysis` exports absolute and relative error, floating-point spacing, scalar conditioning, error bounds, Richardson extrapolation, and convergence-order estimation. `estimate_limit` is available from the underlying `mathforge.numerical_analysis.numerical_analysis` module.

These utilities explain numerical results; they do not make an unstable method stable. In particular, relative error is undefined for zero exact values, and convergence-order estimates require a meaningful sequence of errors. See the [tutorial](../tutorials/numerical-analysis.md) and [reference](../api/numerical-analysis.md).
