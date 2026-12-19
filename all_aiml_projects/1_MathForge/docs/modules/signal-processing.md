# Signal processing

`mathforge.signal_processing` offers `dft`, `idft`, radix-2 `fft`/`ifft`, convolution, cross-correlation, moving averages, low/high-pass filters, and smoothing. Transform outputs are tuples of complex numbers, even when a real input produces real-valued coefficients mathematically.

The DFT accepts any non-empty signal. FFT/IFFT need a power-of-two length. Filters are simple finite-window operations rather than a general digital-filter design framework. See the [signal processing tutorial](../tutorials/signal-processing.md) and [API reference](../api/signal-processing.md).
