# MathForge

MathForge is a pure-Python library for learning, experimenting with, and using foundational scientific-computing algorithms. Its mathematical implementations use the Python standard library; they do not require NumPy, SciPy, or a machine-learning framework.

Version **1.0.0** supports Python **3.11 and later**. The current development environment is Python 3.13.17.

## Start here

1. [Install MathForge](getting-started/installation.md).
2. [Verify the installation](getting-started/verification.md).
3. Work through the [quickstart](getting-started/quickstart.md).
4. Choose a subject in the [tutorials](tutorials/index.md), then use the generated [API reference](api/index.md) for exact signatures.

## What it includes

| Area | Highlights |
| --- | --- |
| Linear algebra | Immutable `Vector` and `Matrix` types; decompositions, solving, least squares, and pseudoinverse |
| Calculus | Limits, numerical and symbolic derivatives, integration, and multivariable finite differences |
| Numerical methods | Root finding, optimization, interpolation, error analysis, and ordinary differential equations |
| Statistics | Descriptive statistics, distributions, inference, resampling, and deterministic random sampling |
| Discrete computation | Information measures, lossless compression, geometry, and signal transforms |

## A small example

```python
from mathforge.linalg import Matrix, Vector, solve

system = Matrix([[3, 1], [1, 2]])
right_hand_side = Vector([9, 8])
solution = solve(system, right_hand_side)

print(solution.values)
```

```text
(2.0, 3.0)
```

MathForge validates dimensions and many domain constraints, but numerical answers are still floating-point approximations. Read the module pages for algorithm-specific assumptions and limitations.

!!! note
    MathForge contains optimization algorithms, but it is not a machine-learning library. Its optimization features are numerical methods.
