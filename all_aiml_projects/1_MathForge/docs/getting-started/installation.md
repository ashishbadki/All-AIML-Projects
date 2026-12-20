# Installation

MathForge declares `requires-python = ">=3.11"` and has no runtime dependencies. The repository contains no evidence of a published PyPI release, so this documentation does not claim that `pip install mathforge` is available from PyPI.

## Local checkout

From the `1_MathForge` directory, create or use a virtual environment and install the project in editable mode:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

On macOS or Linux, use `python3 -m venv .venv`, activate with `source .venv/bin/activate`, and run `python -m pip install -e .`.

For contributors, install the development tools declared in `pyproject.toml`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Install from the repository

The Git remote configured for this checkout is [`ashishbadki/ashishbadki.github.io`](https://github.com/ashishbadki/ashishbadki.github.io). Clone it and install from its MathForge subdirectory:

```powershell
git clone https://github.com/ashishbadki/ashishbadki.github.io.git
Set-Location ashishbadki.github.io\all_aiml_projects\1_MathForge
python -m pip install -e .
```

## Common problems

- **`No module named mathforge`**: activate the environment used for the installation, then repeat the verification command.
- **Python version error**: install Python 3.11 or newer and invoke that interpreter explicitly (`py -3.13` on Windows where available).
- **PowerShell activation is blocked**: invoke `.venv\Scripts\python.exe` directly instead of changing the execution policy.
- **Build tooling is absent**: use the editable installation above; package builds additionally need the `build` tool from the `dev` extra.
