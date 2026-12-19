# Your first MathForge program

Save this as `first_mathforge.py`. It uses a vector and a discrete Fourier transform—two independent MathForge modules.

```python
from mathforge.linalg import Vector
from mathforge.signal_processing import fft

velocity = Vector([3, 4])
print("speed:", velocity.magnitude())
print("unit direction:", velocity.normalize().values)

spectrum = fft([1, 2, 3, 4])
print("DC component:", spectrum[0])
```

```text
speed: 5.0
unit direction: (0.6, 0.8)
DC component: (10+0j)
```

`fft` requires a non-empty input whose length is a power of two. Use `dft` for other non-empty signal lengths; it is the direct, quadratic-time transform.
