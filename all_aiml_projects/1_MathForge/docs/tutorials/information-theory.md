# Information theory and compression

Information theory measures uncertainty. For a discrete distribution \(p\), entropy is

\[
H(p)=-\sum_i p_i\log_b p_i.
\]

```python
from mathforge.information_theory import entropy
from mathforge.information_theory.compression import rle_compress, rle_decompress

print(entropy([0.5, 0.5]))
encoded = rle_compress(b"aaab")
print(rle_decompress(encoded))
```

The compression APIs operate on `bytes`, not text strings. RLE, Huffman, and LZW have separate encoded formats; decompress only data produced by the matching algorithm. Probability distributions passed to information functions are validated and normalized constraints are enforced.
