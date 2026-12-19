# Numerical methods and limitations

MathForge is designed for education and small-to-medium numerical problems. All
floating-point results are approximations.

- Matrix eigenvalue routines use Jacobi rotations for real symmetric matrices.
  SVD is formed through the symmetric eigenproblem for `A.T @ A`; it can lose
  relative accuracy on severely ill-conditioned matrices.
- Iterative solvers and optimization methods report convergence through their
  result structures or raise a convergence error when their iteration budget is
  exhausted. Convergence is not guaranteed for arbitrary user functions.
- FFT uses radix-2 Cooley--Tukey and therefore requires a power-of-two signal
  length. DFT supports every non-empty length at quadratic cost.
- Adaptive RK4 uses step doubling and a local error estimate. Stiff systems may
  require implicit methods, which are outside this library's scope.
- Statistical tests expose their statistic, p-value, and degrees of freedom.
  Users must assess assumptions such as independence, normality, equal variance,
  and adequate expected frequencies.
- Interpolation extrapolation is explicit. High-degree polynomial
  interpolation can be ill-conditioned; splines are generally preferable for
  many points.

Inputs are checked for finiteness and relevant mathematical domain conditions,
but no floating-point implementation can eliminate rounding error or guarantee
the accuracy of an ill-conditioned problem.
