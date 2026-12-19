"""Tests for Huffman coding."""

import pytest

from mathforge.information_theory.compression.huffman import (
    HuffmanError,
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
        b"\x00\xff\x00\xff\x01",
        b"the quick brown fox jumps over the lazy dog",
        b"A" * 1000 + b"B" * 500 + b"C" * 100,
    ],
)
def test_huffman_round_trip(original: bytes) -> None:
    assert decompress(compress(original)) == original


def test_huffman_empty_input() -> None:
    assert decompress(compress(b"")) == b""


def test_huffman_single_symbol() -> None:
    original = b"Z" * 100
    assert decompress(compress(original)) == original


def test_huffman_compresses_skewed_data() -> None:
    original = b"A" * 1000 + b"B" * 10 + b"C" * 5
    assert len(compress(original)) < len(original)


def test_huffman_is_deterministic() -> None:
    original = b"abracadabra"
    assert compress(original) == compress(original)


def test_huffman_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        compress("hello")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        decompress("HUF1")  # type: ignore[arg-type]


def test_huffman_rejects_invalid_header() -> None:
    with pytest.raises(HuffmanError):
        decompress(b"BAD!")


def test_huffman_rejects_truncated_header() -> None:
    with pytest.raises(HuffmanError):
        decompress(b"HUF1")


def test_huffman_rejects_inconsistent_empty_archive() -> None:
    archive = bytearray(compress(b""))
    archive.extend(b"\x00")

    with pytest.raises(HuffmanError):
        decompress(bytes(archive))


def test_huffman_rejects_truncated_payload() -> None:
    archive = compress(b"ABABABABAB")
    with pytest.raises(HuffmanError):
        decompress(archive[:-1])


def test_huffman_single_symbol_needs_no_payload() -> None:
    archive = compress(b"Z" * 100)

    assert archive.startswith(b"HUF2")
    assert len(archive) == 11
    assert decompress(archive) == b"Z" * 100


def test_huffman_sparse_header() -> None:
    archive = compress(b"AAAABBBCC")
    assert archive.startswith(b"HUF2")
    assert decompress(archive) == b"AAAABBBCC"


def test_huffman_rejects_duplicate_symbols() -> None:
    # HUF2, two symbols, same symbol listed twice.
    archive = b"HUF2\x02" + b"A\x00\x00\x00\x01" * 2

    with pytest.raises(HuffmanError):
        decompress(archive)


def test_huffman_rejects_zero_frequency() -> None:
    archive = b"HUF2\x01" + b"A\x00\x00\x00\x00"

    with pytest.raises(HuffmanError):
        decompress(archive)


def test_huffman_single_symbol_has_compact_header() -> None:
    archive = compress(b"Z" * 100)

    assert len(archive) == 11
    assert decompress(archive) == b"Z" * 100