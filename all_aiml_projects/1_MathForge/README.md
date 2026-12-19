# MathForge

MathForge is a pure-Python mathematics and scientific-computing library. Its core implementations use the standard library only; it does not depend on NumPy, SciPy, or machine-learning frameworks.

MathForge targets Python 3.11+ and is released as version 1.0.0.

## Installation

For local development, create and activate a virtual environment, then install the project in editable mode:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Features

- Linear algebra: immutable vectors and matrices, decompositions, symmetric eigenproblems, SVD, pseudoinverse, least squares, projections and iterative linear solvers.
- Calculus: limits, symbolic and numerical differentiation, finite differences, integration, multivariable derivatives and basic optimization.
- Optimization: root finding, gradient methods, Adam/RMSProp, BFGS, Newton and constrained methods.
- Statistics: descriptive statistics, probability rules, distributions, sampling, confidence intervals, hypothesis tests, bootstrap and permutation tests.
- Numerical analysis: error, condition, floating-point and convergence utilities.
- Interpolation: linear, Lagrange/Newton polynomial and natural cubic spline interpolation.
- Signal processing: DFT/FFT, convolution, correlation and basic filters.
- Differential equations: scalar and first-order-system IVP solvers, including adaptive RK4.
- Computational geometry: 2D/3D points, polygon algorithms, hulls and intersections.
- Information theory and lossless compression: entropy measures, RLE, Huffman and LZW.

## Examples

```python
from mathforge.linalg import Matrix, Vector, solve
from mathforge.interpolation import CubicSpline
from mathforge.signal_processing import fft

solution = solve(Matrix([[3, 1], [1, 2]]), Vector([9, 8]))
spline = CubicSpline.fit([0, 1, 2], [0, 1, 0])
spectrum = fft([1, 2, 3, 4])
```

```python
from mathforge.differential_equations import runge_kutta4
from mathforge.statistics.inference import one_sample_t_test

trajectory = runge_kutta4(lambda time, value: value, 0, 1, 1, 0.1)
test = one_sample_t_test([1.1, 1.2, 0.9, 1.0], population_mean=0.0)
```

All numerical algorithms require finite values and validate dimensions and relevant mathematical constraints. Inference routines document their model assumptions in their docstrings.

## Testing and quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

## Building a release

```powershell
.\.venv\Scripts\python.exe -m build
```

This produces a source distribution and universal wheel in `dist/`. Validate a
wheel in a clean environment with `pip install --no-deps dist\mathforge-1.0.0-py3-none-any.whl`.

## Development

Use the `src` layout and retain the public API of existing modules. New mathematical features should include validation, a meaningful docstring, focused unit tests, and no core dependency on third-party numerical packages. See [the development checklist](docs/development_checklist.md) for the completed-module audit.

See the [API reference](docs/api_reference.md), [architecture](docs/architecture.md), and [numerical limitations](docs/mathematics.md) for release documentation.
