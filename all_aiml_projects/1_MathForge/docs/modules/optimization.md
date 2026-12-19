# Optimization and root finding

`mathforge.optimization` provides the concise entry points for bisection, Newton–Raphson, secant, gradient descent, Adam, BFGS, Nesterov acceleration, coordinate descent, and Newton optimization. The underlying `numerical_methods` module also has stochastic/momentum/RMSProp methods, projected and penalty methods, line search, stationary linear-system iterations, and legacy ODE solvers.

Root functions return `RootResult`; optimization functions return `OptimizationResult`. Both records carry convergence-related information. A returned result is not a global-optimality guarantee. Bisection needs a valid sign-changing interval, derivative methods need well-behaved derivative information, and iterative methods may raise `ConvergenceError` when their budget is exhausted.

See [tutorial](../tutorials/optimization.md) and [API reference](../api/optimization.md).
