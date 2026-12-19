"""Run-Length Encoding for byte sequences."""

from __future__ import annotations

_MAGIC = b"RLE1"


class RLEError(ValueError):
    """Raised when an RLE stream is malformed."""


def _write_varint(value: int) -> bytes:
    """Encode a non-negative integer using a variable-length integer."""
    if value < 0:
        raise ValueError("value must be non-negative")

    encoded = bytearray()
    while value >= 0x80:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _read_varint(data: bytes, position: int) -> tuple[int, int]:
    """Read a variable-length integer and return (value, new_position)."""
    value = 0
    shift = 0

    for _ in range(10):
        if position >= len(data):
            raise RLEError("Truncated run length.")

        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift

        if not byte & 0x80:
            return value, position

        shift += 7

    raise RLEError("Run length is too large.")


def compress(data: bytes) -> bytes:
    """Compress bytes using Run-Length Encoding.

    Format:
        RLE1 | varint(run_length) | byte_value | ...
    """
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    result = bytearray(_MAGIC)
    if not data:
        return bytes(result)

    start = 0
    while start < len(data):
        value = data[start]
        end = start + 1

        while end < len(data) and data[end] == value:
            end += 1

        result.extend(_write_varint(end - start))
        result.append(value)
        start = end

    return bytes(result)


def decompress(data: bytes) -> bytes:
    """Decompress an RLE byte stream."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    if not data.startswith(_MAGIC):
        raise RLEError("Invalid RLE header.")

    result = bytearray()
    position = len(_MAGIC)

    while position < len(data):
        count, position = _read_varint(data, position)

        if count == 0:
            raise RLEError("Run length must be positive.")

        if position >= len(data):
            raise RLEError("Missing byte value after run length.")

        value = data[position]
        position += 1
        result.extend(bytes([value]) * count)

    return bytes(result)