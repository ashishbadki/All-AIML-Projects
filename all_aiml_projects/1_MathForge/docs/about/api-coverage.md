# API documentation coverage

The repeatable coverage check is [`scripts/api_coverage.py`](../../scripts/api_coverage.py). It imports each non-package source module, counts unique module-defined public classes and functions (respecting `__all__` when present), and checks that each item's defining module has a mkdocstrings directive under `docs/api/`. Re-export aliases of the same implementation are counted once.

This is **module-level API reference coverage**, not a separate documentation-directive check for every symbol. Each `::: module.name` directive renders that module's public members through mkdocstrings. Docstring coverage is a separate metric.

Current audited result:

| Measure | Result |
| --- | ---: |
| Public classes | 35 |
| Public functions | 191 |
| Public items covered by a defining-module API reference | 226 / 226 |
| Public items with docstrings | 226 / 226 |
| Missing API reference entries | 0 |
| Missing docstrings | 0 |

Run the check with:

```powershell
.\.venv\Scripts\python.exe scripts\api_coverage.py --check
```

`--check` fails only when a public item's defining source module lacks an API-reference directive. It does not assert individual symbol directives. The report keeps docstring coverage separate so a generated signature cannot conceal a missing explanation.
