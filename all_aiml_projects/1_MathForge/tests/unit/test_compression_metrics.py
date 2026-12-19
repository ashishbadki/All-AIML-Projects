"""Tests for compression metrics."""

import pytest

from mathforge.information_theory.compression.metrics import (
    CompressionStats,
    calculate_compression_factor,
    calculate_compression_ratio,
    calculate_space_savings,
    compression_stats,
)


@pytest.mark.parametrize(
    ("original", "compressed", "expected"),
    [
        (1000, 400, 0.4),
        (100, 100, 1.0),
        (100, 150, 1.5),
        (10, 0, 0.0),
        (0, 100, 0.0),
        (0, 0, 0.0),
    ],
)
def test_compression_ratio(
    original: int,
    compressed: int,
    expected: float,
) -> None:
    assert calculate_compression_ratio(original, compressed) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("original", "compressed", "expected"),
    [
        (1000, 400, 2.5),
        (100, 100, 1.0),
        (100, 200, 0.5),
        (100, 0, None),
        (0, 100, 0.0),
    ],
)
def test_compression_factor(
    original: int,
    compressed: int,
    expected: float | None,
) -> None:
    assert calculate_compression_factor(original, compressed) == expected


@pytest.mark.parametrize(
    ("original", "compressed", "expected"),
    [
        (1000, 400, 60.0),
        (100, 100, 0.0),
        (100, 150, -50.0),
        (0, 100, 0.0),
    ],
)
def test_space_savings(
    original: int,
    compressed: int,
    expected: float,
) -> None:
    assert calculate_space_savings(original, compressed) == pytest.approx(
        expected
    )


def test_compression_stats() -> None:
    original = b"A" * 100
    compressed = b"compressed"

    stats = compression_stats(original, compressed)

    assert isinstance(stats, CompressionStats)
    assert stats.original_size == 100
    assert stats.compressed_size == 10
    assert stats.compression_ratio == pytest.approx(0.1)
    assert stats.compression_factor == pytest.approx(10.0)
    assert stats.space_savings == pytest.approx(90.0)
    assert stats.size_difference == 90


def test_empty_compression_stats() -> None:
    stats = compression_stats(b"", b"")

    assert stats.original_size == 0
    assert stats.compressed_size == 0
    assert stats.compression_ratio == 0.0
    assert stats.compression_factor is None
    assert stats.space_savings == 0.0
    assert stats.size_difference == 0


@pytest.mark.parametrize(
    ("original", "compressed"),
    [
        (-1, 10),
        (10, -1),
    ],
)
def test_metrics_reject_negative_sizes(
    original: int,
    compressed: int,
) -> None:
    with pytest.raises(ValueError):
        calculate_compression_ratio(original, compressed)


@pytest.mark.parametrize(
    ("original", "compressed"),
    [
        (True, 10),
        (10, False),
        (1.5, 10),
        (10, 2.5),
    ],
)
def test_metrics_reject_non_integer_sizes(
    original: int,
    compressed: int,
) -> None:
    with pytest.raises(TypeError):
        calculate_compression_ratio(original, compressed)  # type: ignore[arg-type]


def test_compression_stats_reject_non_bytes() -> None:
    with pytest.raises(TypeError):
        compression_stats("original", b"compressed")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        compression_stats(b"original", "compressed")  # type: ignore[arg-type]