# Release process

The current project version is `1.0.0` in `pyproject.toml`. A release should update that version, the root `CHANGELOG.md`, and user-facing documentation only after the underlying behavior is verified.

Suggested quality gate:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\zensical.exe build --clean --strict
.\.venv\Scripts\python.exe -m build
```

The final build creates artifacts in `dist/`. Confirm package contents and install a wheel in a clean environment before publishing. Do not state that a package or documentation site is released until its external deployment has succeeded.
