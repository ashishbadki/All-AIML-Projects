# Verify your installation

Run this command from the project directory after installing MathForge:

```powershell
.\.venv\Scripts\python.exe -c "from mathforge import Matrix, Vector; print((Matrix([[2]]) @ Matrix([[3]])).values, Vector([1, 2]).dimension)"
```

Expected output:

```text
((6.0,),) 2
```

The exact tuple formatting is part of the current `Matrix.values` and `Vector.dimension` interfaces. For a wider smoke check, run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

If the import fails, revisit [installation](installation.md); do not copy the source package into an unrelated Python installation.
