# Architecture

MathForge uses a `src` layout with immutable `Vector` and `Matrix` primitives in
`mathforge.linalg`. Algorithms are organized by numerical domain rather than by
an application framework. Implementations rely on Python's standard library;
there are no runtime dependencies.

Public package initializers expose concise, stable entry points. Lower-level
modules retain specialized APIs where exporting every function at package scope
would create collisions (for example, multiple `gradient_descent` routines).

Tests are organized under `tests/unit`. The suite combines example-based tests,
invalid-input tests, numerical tolerances, malformed-compression archive tests,
and Hypothesis properties for vector/matrix and release-critical numerical
identities.

Distribution metadata is defined in `pyproject.toml`. The `dev` extra contains
only testing, linting, typing, and build tools; numerical algorithms do not use
third-party libraries.
