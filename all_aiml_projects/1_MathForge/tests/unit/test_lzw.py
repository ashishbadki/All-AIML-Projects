"""Tests for LZW compression."""

import pytest

from mathforge.information_theory.compression.lzw import (
    LZWError,
    compress,
    decompress,
)


@pytest.mark.parametrize(
    "original",
    [
        b"",
        b"A",
        b"AAAAAA",
        b"ABABABABAB",
        b"TOBEORNOTTOBEORTOBEORNOT",
        b"abcdef",
        bytes(range(256)),
        b"\x00\xff\x00\xff\x01",
        b"ABCABCABCABCABC",
        b"the quick brown fox jumps over the lazy dog",
    ],
)
def test_lzw_round_trip(original: bytes) -> None:
    assert decompress(compress(original)) == original


def test_lzw_empty_input() -> None:
    assert compress(b"") == b"LZW1"
    assert decompress(b"LZW1") == b""


def test_lzw_single_byte() -> None:
    assert decompress(compress(b"A")) == b"A"


def test_lzw_repeated_pattern() -> None:
    original = b"ABCABCABCABC" * 100
    assert decompress(compress(original)) == original


def test_lzw_handles_all_byte_values() -> None:
    original = bytes(range(256))
    assert decompress(compress(original)) == original


def test_lzw_is_deterministic() -> None:
    original = b"ABABABAABABABA"
    assert compress(original) == compress(original)


def test_lzw_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        compress("hello")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        decompress("LZW1")  # type: ignore[arg-type]


def test_lzw_rejects_invalid_header() -> None:
    with pytest.raises(LZWError):
        decompress(b"BAD!")


def test_lzw_rejects_incomplete_code() -> None:
    with pytest.raises(LZWError):
        decompress(b"LZW1\x00")


def test_lzw_rejects_invalid_first_code() -> None:
    with pytest.raises(LZWError):
        decompress(b"LZW1\x01\x00")


def test_lzw_rejects_invalid_dictionary_code() -> None:
    with pytest.raises(LZWError):
        decompress(b"LZW1\x00A\xff\xff")


def test_lzw_dictionary_limit_round_trip() -> None:
    # Exercise dictionary growth and the maximum dictionary-size behavior.
    original = bytes(range(256)) * 100
    assert decompress(compress(original)) == original