# Contributing to MathForge

Thank you for contributing to MathForge, a pure-Python scientific-computing library. Contributions should improve mathematical correctness, numerical reliability, tests, documentation, or maintainability without adding machine-learning features or core NumPy, SciPy, or scikit-learn dependencies.

## Development setup

Use Python 3.11 or later. From the MathForge project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,docs]"
```

The project uses a `src` layout. Library code is in `src/mathforge`, tests are in `tests`, and documentation sources are in `docs`.

## Workflow

1. Fork [the repository](https://github.com/ashishbadki/ashishbadki.github.io) and clone your fork.
2. Create a focused branch, such as `fix/rk4-step-validation` or `docs/statistics-example`.
3. Make a small, reviewable change with tests and documentation when user-visible behavior changes.
4. Run the checks below before opening a pull request.

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests scripts benchmarks
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe scripts\validate_examples.py
.\.venv\Scripts\python.exe scripts\api_coverage.py --check
.\.venv\Scripts\zensical.exe build --clean --strict
```

## Standards

- Preserve public imports unless a deliberately versioned compatibility change is agreed.
- Validate types, dimensions, finiteness, and mathematical preconditions consistently with nearby code.
- Use tolerances justified by the algorithm and test an analytical result, invariant, boundary condition, or known failure mode.
- Keep type annotations and public docstrings current.
- Keep documentation examples runnable through `scripts/validate_examples.py`; do not present pseudocode as executable code.
- Follow the existing Ruff and mypy configuration and avoid unrelated formatting changes.

## Pull requests

Explain the motivation, mathematical approach, API impact, validation behavior, numerical limitations, tests run, and documentation updates. A maintainer reviews correctness and compatibility before merge. By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
