# Getting started

MathForge is distributed as a conventional Python package with a `src/` layout. Install it into a virtual environment, verify the two package-root types, then explore an area such as linear algebra or interpolation.

- [Installation](installation.md) covers verified local and repository-based options.
- [Verification](verification.md) gives a minimal import check.
- [Quickstart](quickstart.md) builds a small linear system.
- [Your first program](first-program.md) combines several real APIs.

The package root deliberately exports only `Matrix` and `Vector`. Import algorithms from their domain subpackage, for example `from mathforge.signal_processing import fft`.
