"""Report public API documentation coverage from source and API directives.

Methodology: a public API is a module-level class or function in a non-package
source module. Explicit ``__all__`` is respected when present; otherwise public
module-level definitions are used. Aliases of the same implementation are
counted once by their defining module and qualified name. An item is considered
covered by a module-level API reference when its defining module has a
``::: module.name`` directive in ``docs/api``. This does not assert an
individual directive per symbol. Docstring coverage is reported separately and
does not hide a missing module-level API reference.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src" / "mathforge"
API_ROOT = PROJECT_ROOT / "docs" / "api"
DIRECTIVE = re.compile(r"^:::\s+([A-Za-z_][\w.]*)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class PublicItem:
    """A unique public class or function and its documentation status."""

    module: str
    qualname: str
    kind: str
    has_docstring: bool
    module_has_api_reference: bool


def source_modules() -> Iterable[str]:
    """Yield importable non-package MathForge modules."""
    for source in sorted(SOURCE_ROOT.rglob("*.py")):
        if source.name == "__init__.py":
            continue
        relative = source.relative_to(SOURCE_ROOT).with_suffix("")
        yield "mathforge." + ".".join(relative.parts)


def documented_modules() -> set[str]:
    """Return source module names referenced by API documentation directives."""
    return {
        module
        for page in API_ROOT.glob("*.md")
        for module in DIRECTIVE.findall(page.read_text(encoding="utf-8"))
    }


def public_items() -> list[PublicItem]:
    """Load and classify unique source-defined public classes and functions."""
    documented = documented_modules()
    seen: set[tuple[str, str]] = set()
    items: list[PublicItem] = []
    for module_name in source_modules():
        module = importlib.import_module(module_name)
        exports = getattr(module, "__all__", None)
        names = exports if exports is not None else vars(module)
        for name in names:
            if name.startswith("_"):
                continue
            value = getattr(module, name, None)
            if not (inspect.isclass(value) or inspect.isfunction(value)):
                continue
            if value.__module__ != module_name:
                continue
            identity = (value.__module__, value.__qualname__)
            if identity in seen:
                continue
            seen.add(identity)
            items.append(
                PublicItem(
                    module=value.__module__,
                    qualname=value.__qualname__,
                    kind="class" if inspect.isclass(value) else "function",
                    has_docstring=inspect.getdoc(value) is not None,
                    module_has_api_reference=value.__module__ in documented,
                )
            )
    return sorted(items, key=lambda item: (item.module, item.qualname))


def report(items: list[PublicItem]) -> str:
    """Render a deterministic plain-text coverage report."""
    classes = [item for item in items if item.kind == "class"]
    functions = [item for item in items if item.kind == "function"]
    documented = [item for item in items if item.module_has_api_reference]
    missing_docstrings = [item for item in items if not item.has_docstring]
    missing_api = [item for item in items if not item.module_has_api_reference]
    lines = [
        "MathForge module-level API reference coverage",
        f"Public classes: {len(classes)}",
        f"Public functions: {len(functions)}",
        f"Public items covered by a defining-module API reference: {len(documented)} / {len(items)}",
        f"Public items with docstrings: {len(items) - len(missing_docstrings)} / {len(items)}",
        f"Public items lacking a defining-module API reference: {len(missing_api)}",
        f"Missing docstrings: {len(missing_docstrings)}",
    ]
    if missing_api:
        lines.extend(["", "Public items lacking a defining-module API reference:"])
        lines.extend(f"- {item.module}.{item.qualname}" for item in missing_api)
    if missing_docstrings:
        lines.extend(["", "Public items without docstrings:"])
        lines.extend(f"- {item.module}.{item.qualname}" for item in missing_docstrings)
    return "\n".join(lines)


def main() -> int:
    """Print the report and optionally fail when a module API directive is missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a public item's defining module lacks an API directive")
    arguments = parser.parse_args()
    items = public_items()
    print(report(items))
    return int(arguments.check and any(not item.module_has_api_reference for item in items))


if __name__ == "__main__":
    raise SystemExit(main())
