"""Metrics for evaluating byte compression."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CompressionStats:
    """Immutable summary of a compression operation."""

    original_size: int
    compressed_size: int
    compression_ratio: float
    compression_factor: float | None
    space_savings: float
    size_difference: int


def calculate_compression_ratio(
    original_size: int,
    compressed_size: int,
) -> float:
    """Return compressed_size / original_size.

    Returns 0.0 when original_size is zero because the ratio is undefined
    for empty input.
    """
    _validate_sizes(original_size, compressed_size)

    if original_size == 0:
        return 0.0

    return compressed_size / original_size


def calculate_compression_factor(
    original_size: int,
    compressed_size: int,
) -> float | None:
    """Return original_size / compressed_size.

    Returns None when compressed_size is zero.
    """
    _validate_sizes(original_size, compressed_size)

    if compressed_size == 0:
        return None

    return original_size / compressed_size


def calculate_space_savings(
    original_size: int,
    compressed_size: int,
) -> float:
    """Return the percentage of original bytes saved."""
    _validate_sizes(original_size, compressed_size)

    if original_size == 0:
        return 0.0

    return (1.0 - compressed_size / original_size) * 100.0


def _validate_sizes(original_size: int, compressed_size: int) -> None:
    """Validate sizes used by compression metrics."""
    if isinstance(original_size, bool) or not isinstance(original_size, int):
        raise TypeError("original_size must be an integer")

    if isinstance(compressed_size, bool) or not isinstance(compressed_size, int):
        raise TypeError("compressed_size must be an integer")

    if original_size < 0 or compressed_size < 0:
        raise ValueError("Sizes cannot be negative.")


def compression_stats(
    original: bytes,
    compressed: bytes,
) -> CompressionStats:
    """Calculate a complete compression summary from two byte streams."""
    if not isinstance(original, bytes):
        raise TypeError("original must be bytes")

    if not isinstance(compressed, bytes):
        raise TypeError("compressed must be bytes")

    original_size = len(original)
    compressed_size = len(compressed)

    return CompressionStats(
        original_size=original_size,
        compressed_size=compressed_size,
        compression_ratio=calculate_compression_ratio(
            original_size,
            compressed_size,
        ),
        compression_factor=calculate_compression_factor(
            original_size,
            compressed_size,
        ),
        space_savings=calculate_space_savings(
            original_size,
            compressed_size,
        ),
        size_difference=original_size - compressed_size,
    )