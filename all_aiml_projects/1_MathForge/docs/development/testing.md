# Testing

The project uses pytest and configures `tests` as its test path with `src` on Python's import path.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Run a focused test while developing a module:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_vectors.py -v
```

The suite contains example-based and property-based tests, numerical tolerances, invalid-input cases, and malformed compression data. Tests are evidence for specified behavior, not proof that an iterative algorithm will converge on arbitrary inputs.

Build documentation before submitting documentation changes:

```powershell
.\.venv\Scripts\zensical.exe build --clean --strict
```
