# Information theory and compression

`mathforge.information_theory` exports entropy, joint/conditional entropy, cross entropy, KL and Jensen–Shannon divergence, mutual information, information gain, entropy rate, and perplexity. These functions validate probability distributions and allow a logarithm base.

`mathforge.information_theory.compression` supplies run-length encoding, Huffman coding, LZW, and `CompressionStats`. Its public compression names are explicitly prefixed (`rle_compress`, `huffman_decompress`, and so on) to avoid ambiguity. All three codecs operate on `bytes`.

Use [information theory tutorial](../tutorials/information-theory.md) for a round trip and [API reference](../api/information-theory.md) for encoded-data error behavior.
