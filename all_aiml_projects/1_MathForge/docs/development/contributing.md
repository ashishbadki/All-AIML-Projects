# Contributing

Contributions should preserve MathForge's core principles: mathematical correctness, clear Python architecture, validation, tests, and educational documentation.

1. Fork the [repository](https://github.com/ashishbadki/ashishbadki.github.io) and clone your fork.
2. Create a focused branch, for example `docs/interpolation-guide` or `fix/qr-validation`.
3. Follow the [development setup](development-setup.md).
4. Add focused tests for behavior and edge cases; retain existing public imports unless a change is explicitly versioned.
5. Run the checks in [testing](testing.md) and [code quality](code-quality.md).
6. Open a pull request describing the mathematical change, validation behavior, numerical limitations, and documentation impact.

Do not add NumPy, SciPy, or scikit-learn as a dependency for a core mathematical implementation. Avoid claiming an algorithm's correctness, complexity, or convergence beyond what source and tests establish.

Documentation contributions must use verified import paths, runnable code, and links that build locally.
