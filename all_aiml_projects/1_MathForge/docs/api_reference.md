# API reference

MathForge uses importable subpackages. Functions validate finite numeric inputs,
dimensions, and algorithm-specific constraints; invalid inputs raise `TypeError`
or `ValueError` (or the documented domain-specific exception).

| Area | Import path | Main public API |
| --- | --- | --- |
| Linear algebra | `mathforge.linalg` | `Vector`, `Matrix`, `solve`, `least_squares`, `pseudoinverse`, `condition_number`, `cholesky_decomposition`, `symmetric_eigendecomposition` |
| Calculus | `mathforge.calculus.calculus` | limits, numerical/symbolic derivatives, integration, gradients and Hessians |
| Optimization | `mathforge.optimization` | `bisection`, `newton_raphson`, `secant`, gradient methods, BFGS, Newton and coordinate descent |
| Probability | `mathforge.statistics.probability` | descriptive statistics, probability rules, common PMF/PDF/CDF functions and sampling |
| Distributions | `mathforge.statistics.distributions` | Beta/Gamma/Multinomial functions, quantiles and `RandomGenerator` |
| Inference | `mathforge.statistics.inference` | confidence intervals, t-tests, chi-square, ANOVA, bootstrap and permutation tests |
| Numerical analysis | `mathforge.numerical_analysis` | error metrics, floating-point spacing, Richardson extrapolation and convergence order |
| Interpolation | `mathforge.interpolation` | linear, Lagrange/Newton polynomial interpolation and `CubicSpline` |
| Signal processing | `mathforge.signal_processing` | DFT/IDFT, radix-2 FFT/IFFT, convolution, correlation and filters |
| Differential equations | `mathforge.differential_equations` | Euler, improved Euler, midpoint, RK4 and adaptive RK4 IVP solvers |
| Geometry | `mathforge.geometry` | `Point2D`, `Point3D`, distances, intersections, containment, hulls and centroids |
| Information theory | `mathforge.information_theory` | entropy, divergence, mutual information and related measures |
| Compression | `mathforge.information_theory.compression` | RLE, Huffman, LZW and compression metrics |

The package-root import intentionally remains small:

```python
from mathforge import Matrix, Vector
```

Use a subpackage import for algorithms to keep names explicit and avoid a large,
ambiguous root namespace.
