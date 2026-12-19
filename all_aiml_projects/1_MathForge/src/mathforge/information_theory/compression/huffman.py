
"""Huffman coding for byte sequences using a sparse frequency header."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

_MAGIC = b"HUF2"
_ALPHABET_SIZE = 256
_MAX_FREQUENCY = (1 << 32) - 1


class HuffmanError(ValueError):
    """Raised when a Huffman stream is malformed."""


@dataclass(slots=True)
class _Node:
    """A node in a Huffman tree."""

    symbol: int | None
    left: _Node | None = None
    right: _Node | None = None


def _build_tree(frequencies: dict[int, int]) -> _Node | None:
    """Build a deterministic Huffman tree."""
    heap: list[tuple[int, int, int, _Node]] = []
    serial = 0

    for symbol, frequency in sorted(frequencies.items()):
        node = _Node(symbol)
        heapq.heappush(heap, (frequency, symbol, serial, node))
        serial += 1

    if not heap:
        return None

    while len(heap) > 1:
        left_frequency, left_min, _, left = heapq.heappop(heap)
        right_frequency, right_min, _, right = heapq.heappop(heap)

        parent = _Node(None, left, right)
        heapq.heappush(
            heap,
            (
                left_frequency + right_frequency,
                min(left_min, right_min),
                serial,
                parent,
            ),
        )
        serial += 1

    return heap[0][3]


def _build_codes(root: _Node | None) -> dict[int, str]:
    """Generate prefix-free Huffman codes."""
    if root is None:
        return {}

    codes: dict[int, str] = {}

    def visit(node: _Node, prefix: str) -> None:
        if node.symbol is not None:
            codes[node.symbol] = prefix or "0"
            return

        if node.left is None or node.right is None:
            raise HuffmanError("Invalid Huffman tree.")

        visit(node.left, prefix + "0")
        visit(node.right, prefix + "1")

    visit(root, "")
    return codes


def _pack_bits(bits: str) -> bytes:
    """Pack binary digits into bytes using zero padding."""
    result = bytearray()

    for start in range(0, len(bits), 8):
        chunk = bits[start:start + 8].ljust(8, "0")
        result.append(int(chunk, 2))

    return bytes(result)


def compress(data: bytes) -> bytes:
    """Compress bytes using Huffman coding and a sparse frequency header."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    frequencies: dict[int, int] = {}
    for value in data:
        frequencies[value] = frequencies.get(value, 0) + 1

    if any(value > _MAX_FREQUENCY for value in frequencies.values()):
        raise ValueError("Input frequency exceeds the format limit.")

    header = bytearray(_MAGIC)
    header.extend(len(frequencies).to_bytes(2, "big"))

    for symbol, frequency in sorted(frequencies.items()):
        header.append(symbol)
        header.extend(frequency.to_bytes(4, "big"))

    if not data or len(frequencies) == 1:
        return bytes(header)

    root = _build_tree(frequencies)
    codes = _build_codes(root)
    bits = "".join(codes[value] for value in data)

    return bytes(header) + _pack_bits(bits)


def decompress(data: bytes) -> bytes:
    """Decompress a sparse-header Huffman archive."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")

    if len(data) < 6 or not data.startswith(_MAGIC):
        raise HuffmanError("Invalid or truncated Huffman header.")

    symbol_count = int.from_bytes(data[4:6], "big")

    if symbol_count > _ALPHABET_SIZE:
        raise HuffmanError("Invalid symbol count.")

    header_end = 6 + symbol_count * 5
    if len(data) < header_end:
        raise HuffmanError("Truncated frequency table.")

    frequencies: dict[int, int] = {}
    position = 6

    for _ in range(symbol_count):
        symbol = data[position]
        frequency = int.from_bytes(data[position + 1:position + 5], "big")
        position += 5

        if symbol in frequencies:
            raise HuffmanError("Duplicate symbol in frequency table.")

        if frequency == 0:
            raise HuffmanError("Symbol frequency must be positive.")

        frequencies[symbol] = frequency

    expected_length = sum(frequencies.values())
    payload = data[header_end:]

    if expected_length == 0:
        if symbol_count != 0 or payload:
            raise HuffmanError("Invalid empty Huffman archive.")
        return b""

    if symbol_count == 0:
        raise HuffmanError("Missing Huffman symbols.")

    root = _build_tree(frequencies)
    if root is None:
        raise HuffmanError("Missing Huffman tree.")

    if root.symbol is not None:
        if payload:
            raise HuffmanError("Unexpected payload for a single-symbol stream.")
        return bytes([root.symbol]) * expected_length

    result = bytearray()
    node: _Node = root
    bits_consumed = 0

    for byte in payload:
        for shift in range(7, -1, -1):
            bit = (byte >> shift) & 1
            next_node = node.right if bit else node.left

            if next_node is None:
                raise HuffmanError("Invalid Huffman bitstream.")

            node = next_node
            bits_consumed += 1

            if node.symbol is not None:
                result.append(node.symbol)
                node = root

                if len(result) == expected_length:
                    break

        if len(result) == expected_length:
            break

    if len(result) != expected_length:
        raise HuffmanError("Huffman payload ended before all symbols were decoded.")

    expected_payload_size = (bits_consumed + 7) // 8

    if len(payload) != expected_payload_size:
        raise HuffmanError("Unexpected trailing bytes in Huffman payload.")

    padding_bits = expected_payload_size * 8 - bits_consumed

    if padding_bits:
        padding_mask = (1 << padding_bits) - 1
        if payload[-1] & padding_mask:
            raise HuffmanError("Huffman padding bits must be zero.")

    decoded_frequencies: dict[int, int] = {}
    for symbol in result:
        decoded_frequencies[symbol] = decoded_frequencies.get(symbol, 0) + 1

    if decoded_frequencies != frequencies:
        raise HuffmanError("Decoded frequencies do not match the header.")

    return bytes(result)
