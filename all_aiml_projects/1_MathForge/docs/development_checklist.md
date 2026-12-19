# MathForge development checklist

Status after the scientific-computing completion pass:

| Module | Audit result | Delivered and verified |
| --- | --- | --- |
| Advanced linear algebra | Already substantially implemented in `Matrix` and `linalg.advanced` | Eigenpairs for symmetric matrices, SVD, LU/QR, rank, solve, least squares, condition number, projection, pseudoinverse, iterative solvers |
| Numerical analysis | Missing | Error, floating-point, condition, bound, Richardson, and convergence utilities |
| Advanced calculus | Already implemented | Finite differences, higher derivatives, composite/adaptive/Gaussian integration and estimates |
| Interpolation | Missing | Linear, Lagrange/Newton polynomial, divided differences, natural cubic spline, explicit extrapolation policies |
| Advanced optimization | Partially implemented | Existing first-order, BFGS, constraints and line search plus Nesterov, coordinate descent and Newton optimization |
| Probability distributions | Partially implemented | Existing common PMF/PDF/CDF plus Beta/Gamma/Multinomial PMFs and isolated deterministic random generator |
| Statistical inference | Partially implemented | Confidence interval, t-tests, chi-square, ANOVA, effect size, bootstrap and permutation test |
| Signal processing | Missing | DFT/IDFT, radix-2 FFT/IFFT, convolution, correlation, moving-average and pass filters |
| Differential equations | Partially implemented in numerical methods | Dedicated Euler/Heun/midpoint/RK4 and adaptive RK4 IVP solver |
| Computational geometry | Missing | 2D/3D points, distances, intersections, containment, shoelace area, hull and centroid |

All new public functionality is covered by `tests/unit/test_expanded_modules.py`; pre-existing modules retain their original tests.
