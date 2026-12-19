# Frequently asked questions

## Does MathForge require NumPy or SciPy?

No. `pyproject.toml` declares no runtime dependencies, and the core implementation is standard-library based.

## Which Python versions are supported?

The package metadata requires Python 3.11 or later. The audited development environment uses Python 3.13.17.

## Is MathForge an ML library?

No. It includes mathematical optimization, statistics, and probability, but does not implement machine-learning functionality.

## Why is an algorithm missing from the package root?

The root intentionally exports only `Matrix` and `Vector`. Import other features from their named domain subpackage to avoid ambiguous names.

## Is every numerical result exact?

No. Floating-point algorithms approximate real arithmetic. Some methods have additional requirements such as symmetry, nonsingularity, a power-of-two signal length, or a convergence assumption. Refer to the relevant module guide and API page.
