# Calculus

The `mathforge.calculus.calculus` module implements one-sided and two-sided limits, continuity checks, finite-difference derivatives, a symbolic expression tree, fixed and adaptive integration, multivariable derivatives, and a simple gradient-descent helper.

Import from the concrete module because `mathforge.calculus` currently exposes no convenience re-exports:

```python
from mathforge.calculus.calculus import derivative, simpsons_rule, variable
```

Finite-difference and quadrature results depend on step size, interval partitioning, and smoothness. Limit and integration functions use dedicated calculus exceptions for invalid inputs or failed numerical conditions. [Calculus tutorial](../tutorials/calculus.md) gives a minimal example; the [API page](../api/calculus.md) lists all functions and result records.
