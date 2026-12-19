# Architecture

MathForge uses a `src` layout with immutable `Vector` and `Matrix` primitives in `mathforge.linalg`. Algorithms are organized by mathematical domain, not by a framework. Core implementations rely on the Python standard library and the package declares no runtime dependencies.

Public package initializers expose concise entry points. Lower-level modules retain specialized APIs where exporting every function at package scope would create collisions—for example, more than one numerical gradient-descent implementation exists.

Tests live under `tests/unit`; examples, benchmarks, experiments, and a dashboard are separate from the library package. Distribution metadata is defined in `pyproject.toml`. The `dev` extra holds test, lint, typing, property-test, and build tools rather than numerical runtime dependencies.

The documentation site is built from `docs/` by Zensical. API pages use the source-aware mkdocstrings integration with `src` as an import path.
