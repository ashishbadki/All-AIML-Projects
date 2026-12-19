"""Tests for Run-Length Encoding."""

import pytest

from mathforge.information_theory.compression.rle import (
    RLEError,
    compress,
    decompress,
)


@pytest.mark.parametrize(
    "original",
    [
        b"",
        b"A",
        b"AAAAAA",
        b"AAABBBCCDAA",
        b"abcdef",
        bytes(range(256)),
        b"\x00\x00\x00\xff\xff\x01",
        b"A" * 10000,
    ],
)
def test_rle_round_trip(original: bytes) -> None:
    assert decompress(compress(original)) == original


def test_rle_compresses_repeated_data() -> None:
    original = b"A" * 100
    assert len(compress(original)) < len(original)


def test_rle_handles_all_byte_values() -> None:
    original = bytes(range(256))
    assert decompress(compress(original)) == original


def test_rle_empty_input() -> None:
    assert compress(b"") == b"RLE1"
    assert decompress(b"RLE1") == b""


def test_rle_rejects_non_bytes_input() -> None:
    with pytest.raises(TypeError):
        compress("hello")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        decompress("RLE1")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid",
    [
        b"",
        b"BAD!",
        b"RLE1\x01",
        b"RLE1\x00A",
        b"RLE1\x80",
    ],
)
def test_rle_rejects_malformed_streams(invalid: bytes) -> None:
    with pytest.raises(RLEError):
        decompress(invalid)


def test_rle_rejects_truncated_varint() -> None:
    with pytest.raises(RLEError):
        decompress(b"RLE1\x80")


def test_rle_rejects_missing_value() -> None:
    with pytest.raises(RLEError):
        decompress(b"RLE1\x01")


def test_rle_rejects_zero_run_length() -> None:
    with pytest.raises(RLEError):
        decompress(b"RLE1\x00A")