# Code quality

The declared development checks are Ruff and mypy:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts benchmarks
.\.venv\Scripts\python.exe -m mypy src
```

Use explicit types at public boundaries, input validation consistent with nearby code, meaningful exception messages, and immutable result structures where established by the module. Keep algorithms standard-library based.

For documentation, a strict Zensical build catches configuration and many content errors. Review generated API pages after changing public signatures; mkdocstrings reads the source, so it makes signature drift visible.
