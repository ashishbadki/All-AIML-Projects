# Signal processing

Discrete transforms map a finite signal into frequency components. MathForge provides a direct DFT for all non-empty lengths and a radix-2 FFT for power-of-two lengths.

```python
from mathforge.signal_processing import fft, ifft, moving_average

signal = [1, 2, 3, 4]
print(fft(signal)[0])
print(ifft(fft(signal)))
print(moving_average(signal, 2))
```

The DFT is \(O(n^2)\); the recursive radix-2 FFT is \(O(n\log n)\), subject to its power-of-two length requirement. Convolution and cross-correlation return finite tuples; moving-average and simple pass filters require a valid positive window.
