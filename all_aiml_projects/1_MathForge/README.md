# MathForge

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

MathForge is a pure-Python mathematics and scientific-computing library. Its core implementations use the standard library only; it does not depend on NumPy, SciPy, or machine-learning frameworks. Version 1.0.0 requires Python 3.11 or later.

The documentation source and deployment workflow live in this project. Build the website locally with `zensical serve`; the GitHub Pages workflow publishes it after GitHub Pages is configured to use GitHub Actions. The repository is [ashishbadki/ashishbadki.github.io](https://github.com/ashishbadki/ashishbadki.github.io).

## Documentation

- [Read the documentation in this checkout](docs/index.md)
- [Browse the documentation source on GitHub](https://github.com/ashishbadki/ashishbadki.github.io/tree/main/all_aiml_projects/1_MathForge/docs)

The Pages deployment target is configured, but this README deliberately does not claim a live Pages URL before the workflow has run successfully.

## Installation

The repository does not establish that a PyPI package has been published. Install a checkout in editable mode:

```powershell
git clone https://github.com/ashishbadki/ashishbadki.github.io.git
Set-Location ashishbadki.github.io\all_aiml_projects\1_MathForge
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m ruff check src tests scripts benchmarks
```

For development tools, use `-e ".[dev]"`. See the [installation guide](docs/getting-started/installation.md) and [verification guide](docs/getting-started/verification.md).

## Quick start

```python
from mathforge.linalg import Matrix, Vector, solve

solution = solve(Matrix([[3, 1], [1, 2]]), Vector([9, 8]))
print(solution.values)  # (2.0, 3.0)
```

## Capabilities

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

## More examples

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

Read the [tutorials](docs/tutorials/index.md), [module guide](docs/modules/index.md), and generated [API reference](docs/api/index.md) for real import paths, algorithms, limitations, and examples.

## Testing and quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests scripts benchmarks
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe scripts\validate_examples.py
.\.venv\Scripts\python.exe scripts\api_coverage.py --check
.\.venv\Scripts\zensical.exe build --clean --strict
```

## Building a release

```powershell
.\.venv\Scripts\python.exe -m build
```

This produces a source distribution and universal wheel in `dist/`. Validate
them with `.\.venv\Scripts\python.exe scripts\verify_distribution.py dist`; the verifier
also installs the wheel in a new temporary virtual environment and exercises
representative public APIs.

## Development

Use the `src` layout and retain the public API of existing modules. New mathematical features should include validation, a meaningful docstring, focused unit tests, and no core dependency on third-party numerical packages. See the [contribution guide](docs/development/contributing.md), [development setup](docs/development/development-setup.md), and [development checklist](docs/development_checklist.md).

See the legacy [API summary](docs/api_reference.md), [architecture](docs/architecture.md), and [numerical limitations](docs/mathematics.md) for release documentation.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, mathematical correctness expectations, checks, and pull-request guidance. Community participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

MathForge is licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ashish Badki. See [LICENSE-STATUS.md](LICENSE-STATUS.md) for the implementation status.
