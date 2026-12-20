# Release process

The current project version is `1.0.0` in `pyproject.toml`. A release should update that version, the root `CHANGELOG.md`, and user-facing documentation only after the underlying behavior is verified. Do not change the version just to run this process.

Suggested quality gate:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests scripts benchmarks
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe scripts\validate_examples.py
.\.venv\Scripts\python.exe scripts\api_coverage.py --check
.\.venv\Scripts\zensical.exe build --clean --strict
.\.venv\Scripts\python.exe -m build
.\.venv\Scripts\python.exe scripts\verify_distribution.py dist
```

The final build creates artifacts in `dist/`. Confirm package contents and install a wheel and source distribution in clean environments before publishing. Confirm that the MIT `LICENSE` text and its copyright notice are present in both artifacts before distributing a public release.

Create an annotated tag using the existing `mathforge-v*` convention only after the quality gate and release notes are approved. The repository's release workflow runs the quality gate, builds artifacts, and creates a GitHub Release for an already-pushed tag. It deliberately does not upload to PyPI.

For a future PyPI trusted publisher, a project owner must first create or claim the PyPI project, then configure PyPI's trusted-publisher record for this GitHub repository, workflow filename, and an approved GitHub Environment. Add an OIDC publishing job only after that external configuration and explicit authorization are in place; never add long-lived PyPI tokens to repository secrets.
