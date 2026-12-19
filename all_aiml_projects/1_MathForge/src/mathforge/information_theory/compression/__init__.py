"""Compression algorithms and compression metrics."""

from mathforge.information_theory.compression.huffman import HuffmanError
from mathforge.information_theory.compression.huffman import (
    compress as huffman_compress,
)
from mathforge.information_theory.compression.huffman import (
    decompress as huffman_decompress,
)
from mathforge.information_theory.compression.lzw import LZWError
from mathforge.information_theory.compression.lzw import compress as lzw_compress
from mathforge.information_theory.compression.lzw import decompress as lzw_decompress
from mathforge.information_theory.compression.metrics import (
    CompressionStats,
    calculate_compression_factor,
    calculate_compression_ratio,
    calculate_space_savings,
    compression_stats,
)
from mathforge.information_theory.compression.rle import RLEError
from mathforge.information_theory.compression.rle import compress as rle_compress
from mathforge.information_theory.compression.rle import decompress as rle_decompress

__all__ = [
    "CompressionStats",
    "HuffmanError",
    "LZWError",
    "RLEError",
    "calculate_compression_factor",
    "calculate_compression_ratio",
    "calculate_space_savings",
    "compression_stats",
    "huffman_compress",
    "huffman_decompress",
    "lzw_compress",
    "lzw_decompress",
    "rle_compress",
    "rle_decompress",
]