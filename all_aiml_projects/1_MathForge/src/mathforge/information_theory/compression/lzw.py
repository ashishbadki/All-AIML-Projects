"""LZW compression and decompression for byte sequences."""

from __future__ import annotations

_MAGIC = b"LZW1"
_INITIAL_DICTIONARY_SIZE = 256
_MAX_DICTIONARY_SIZE = 1 << 16
_CODE_SIZE = 2


class LZWError(ValueError):
    """Raised when an LZW stream is malformed."""


def compress(data: bytes) -> bytes:
    """Compress bytes using the Lempel-Ziv-Welch algorithm.

    The archive stores each dictionary code as an unsigned 16-bit integer.
    """
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    result = bytearray(_MAGIC)

    if not data:
        return bytes(result)

    dictionary = {
        bytes([value]): value
        for value in range(_INITIAL_DICTIONARY_SIZE)
    }
    next_code = _INITIAL_DICTIONARY_SIZE

    current = b""
    codes: list[int] = []

    for value in data:
        candidate = current + bytes([value])

        if candidate in dictionary:
            current = candidate
            continue

        codes.append(dictionary[current])
        if next_code < _MAX_DICTIONARY_SIZE:
            dictionary[candidate] = next_code
            next_code += 1

        current = bytes([value])

    if current:
        codes.append(dictionary[current])

    for code in codes:
        result.extend(code.to_bytes(_CODE_SIZE, "big"))

    return bytes(result)


def decompress(data: bytes) -> bytes:
    """Decompress an LZW archive."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    if not data.startswith(_MAGIC):
        raise LZWError("Invalid LZW header.")

    payload = data[len(_MAGIC):]

    if len(payload) % _CODE_SIZE:
        raise LZWError("LZW payload contains an incomplete code.")

    if not payload:
        return b""

    codes = [
        int.from_bytes(payload[index : index + _CODE_SIZE], "big")
        for index in range(0, len(payload), _CODE_SIZE)
    ]

    if codes[0] >= _INITIAL_DICTIONARY_SIZE:
        raise LZWError("First LZW code must be an initial byte value.")

    dictionary = {
        value: bytes([value])
        for value in range(_INITIAL_DICTIONARY_SIZE)
    }
    next_code = _INITIAL_DICTIONARY_SIZE

    first_entry = dictionary[codes[0]]
    result = bytearray(first_entry)
    previous = first_entry

    for code in codes[1:]:
        if code in dictionary:
            entry = dictionary[code]
        elif code == next_code and next_code < _MAX_DICTIONARY_SIZE:
            # Special KwKwK case.
            entry = previous + previous[:1]
        else:
            raise LZWError(f"Invalid LZW code: {code}")

        result.extend(entry)

        if next_code < _MAX_DICTIONARY_SIZE:
            dictionary[next_code] = previous + entry[:1]
            next_code += 1

        previous = entry

    return bytes(result)