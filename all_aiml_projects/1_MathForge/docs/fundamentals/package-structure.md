# Package structure

MathForge uses a `src` layout. The package code lives under `src/mathforge`; tests are in `tests/unit`, runnable examples in `examples`, and documentation source in `docs`.

```text
1_MathForge/
├── src/mathforge/       # library modules
├── tests/unit/          # pytest suite
├── examples/            # executable examples
├── docs/                # this website's source
└── pyproject.toml       # packaging and tool configuration
```

The root import is intentionally compact:

```python
from mathforge import Matrix, Vector
```

Most algorithms have an explicit domain import, such as `mathforge.interpolation`, `mathforge.geometry`, or `mathforge.differential_equations`. See the [module guide](../modules/index.md) for the supported entry points.
