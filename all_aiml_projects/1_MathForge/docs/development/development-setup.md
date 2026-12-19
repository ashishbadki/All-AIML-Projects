# Development setup

Use the repository's existing virtual environment when it is available; do not create a second one just to build documentation.

```powershell
Set-Location all_aiml_projects\1_MathForge
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Documentation tooling is intentionally isolated from runtime dependencies. The checked environment contains Zensical 0.1.7 and mkdocstrings-python 2.0.11. A fresh contributor can install the declared documentation extra:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[docs]"
```

Preview the website with:

```powershell
.\.venv\Scripts\zensical.exe serve
```

The source configuration is `mkdocs.yml`; generated output is `site/` and is ignored by Git.
