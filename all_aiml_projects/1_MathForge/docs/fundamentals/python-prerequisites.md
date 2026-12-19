# Python prerequisites

You only need basic Python to begin: variables and numeric expressions, lists/tuples, functions, imports, classes and objects, exceptions, virtual environments, and `pip`. MathForge examples intentionally use those concepts directly.

```python
from mathforge.linalg import Vector

values = [3, 4]                 # list
vector = Vector(values)         # object construction
try:
    print(vector.normalize())    # method call
except ValueError as error:      # exception handling
    print(error)
```

MathForge does not replace the Python tutorial. The authoritative starting point is the [Python tutorial](https://docs.python.org/3/tutorial/), followed by the [venv documentation](https://docs.python.org/3/library/venv.html) and the [pip user guide](https://pip.pypa.io/en/stable/user_guide/).

Use a virtual environment per project so library and documentation tools do not alter your system Python installation.
