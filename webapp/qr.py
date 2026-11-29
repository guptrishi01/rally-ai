"""A small, dependency-free QR code encoder for the phone-pairing screen.

The laptop shows a QR code holding the LAN address and a one-time pairing
code. Generating it here, rather than calling a QR web service, keeps the
pairing code off every third-party server (it is a secret for a few
minutes) and adds no package: what this needs from the QR standard
(ISO/IEC 18004) is small - byte mode, error-correction level M, versions 1
to 10 - and that is all this implements.

Level M recovers about 15% damage, which is what a phone camera pointed at
a laptop screen needs; anything above version 10 (213 bytes at level M)
is far more than a URL with an 8-digit code will ever take.

The construction follows the standard step for step: encode the bytes,
split into blocks, add Reed-Solomon error correction over GF(256),
interleave, place in the zigzag order around the function patterns, then
pick the mask with the lowest penalty score. tests/webapp/test_qr.py
decodes the result with OpenCV's independent decoder rather than trusting
this construction to check itself.
"""

from __future__ import annotations

# Per version, for level M: (error-correction codewords per block,
# [(number of blocks, data codewords per block), ...]).
_LEVEL_M_BLOCKS: dict[int, tuple[int, list[tuple[int, int]]]] = {
    1: (10, [(1, 16)]),
    2: (16, [(1, 28)]),
    3: (26, [(1, 44)]),
    4: (18, [(2, 32)]),
    5: (24, [(2, 43)]),
    6: (16, [(4, 27)]),
    7: (18, [(4, 31)]),
    8: (22, [(2, 38), (2, 39)]),
    9: (22, [(3, 36), (2, 37)]),
    10: (26, [(4, 43), (1, 44)]),
}
_ALIGNMENT_CENTRES: dict[int, list[int]] = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
    7: [6, 22, 38],
    8: [6, 24, 42],
    9: [6, 26, 46],
    10: [6, 28, 50],
}
_LEVEL_M_FORMAT_BITS = 0b00  # L=01, M=00, Q=11, H=10
_MAX_VERSION = max(_LEVEL_M_BLOCKS)


class QRCapacityError(ValueError):
    """The text is too long for the versions this encoder supports."""


def _data_capacity(version: int) -> int:
    """How many data codewords a version holds at level M."""
    _, groups = _LEVEL_M_BLOCKS[version]
    return sum(count * size for count, size in groups)


def _gf_multiply(x: int, y: int) -> int:
    """Multiplies two elements of GF(256) under the QR polynomial 0x11D."""
    result = 0
    for bit in range(7, -1, -1):
        result = (result << 1) ^ ((result >> 7) * 0x11D)
        result ^= ((y >> bit) & 1) * x
    return result


def _rs_divisor(degree: int) -> list[int]:
    """The Reed-Solomon generator polynomial of a degree, highest term dropped."""
    result = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            result[j] = _gf_multiply(result[j], root)
            if j + 1 < degree:
                result[j] ^= result[j + 1]
        root = _gf_multiply(root, 0x02)
    return result


def _rs_remainder(data: list[int], divisor: list[int]) -> list[int]:
    """The error-correction codewords for one block of data."""
    result = [0] * len(divisor)
    for byte in data:
        factor = byte ^ result.pop(0)
        result.append(0)
        for i, coefficient in enumerate(divisor):
            result[i] ^= _gf_multiply(coefficient, factor)
    return result


def _codewords(payload: bytes) -> tuple[int, list[int]]:
    """Encodes bytes into the final interleaved codeword sequence.

    Args:
        payload: The bytes to encode.

    Returns:
        (version, codewords): the smallest version that fits, and every
        data and error-correction codeword in placement order.

    Raises:
        QRCapacityError: If no supported version is big enough.
    """
    for version in range(1, _MAX_VERSION + 1):
        count_bits = 8 if version <= 9 else 16
        needed_bits = 4 + count_bits + 8 * len(payload)
        if needed_bits <= _data_capacity(version) * 8:
            break
    else:
        raise QRCapacityError(
            f"{len(payload)} bytes is too long for a version-{_MAX_VERSION} QR code."
        )

    bits: list[int] = []

    def append(value: int, length: int) -> None:
        bits.extend((value >> i) & 1 for i in range(length - 1, -1, -1))

    append(0b0100, 4)  # byte mode
    append(len(payload), count_bits)
    for byte in payload:
        append(byte, 8)
    capacity_bits = _data_capacity(version) * 8
    append(0, min(4, capacity_bits - len(bits)))  # terminator
    append(0, (-len(bits)) % 8)
    data = [int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = (0xEC, 0x11)
    while len(data) < _data_capacity(version):
        data.append(pad[(len(data) - len(bits) // 8) % 2])

    ec_length, groups = _LEVEL_M_BLOCKS[version]
    divisor = _rs_divisor(ec_length)
    blocks: list[tuple[list[int], list[int]]] = []
    offset = 0
    for count, size in groups:
        for _ in range(count):
            chunk = data[offset : offset + size]
            offset += size
            blocks.append((chunk, _rs_remainder(chunk, divisor)))

    interleaved: list[int] = []
    for i in range(max(len(chunk) for chunk, _ in blocks)):
        interleaved.extend(chunk[i] for chunk, _ in blocks if i < len(chunk))
    for i in range(ec_length):
        interleaved.extend(ec[i] for _, ec in blocks)
    return version, interleaved


class _Grid:
    """The module grid under construction, with function modules tracked."""

    def __init__(self, version: int) -> None:
        self.version = version
        self.size = 4 * version + 17
        self.dark = [[False] * self.size for _ in range(self.size)]
        self.function = [[False] * self.size for _ in range(self.size)]

    def set_function(self, col: int, row: int, dark: bool) -> None:
        self.dark[row][col] = dark
        self.function[row][col] = True

    def draw_function_patterns(self) -> None:
        size = self.size
        for i in range(size):
            self.set_function(6, i, i % 2 == 0)
            self.set_function(i, 6, i % 2 == 0)
        for col, row in ((3, 3), (size - 4, 3), (3, size - 4)):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    x, y = col + dx, row + dy
                    if 0 <= x < size and 0 <= y < size:
                        self.set_function(x, y, max(abs(dx), abs(dy)) not in (2, 4))
        centres = _ALIGNMENT_CENTRES[self.version]
        last = len(centres) - 1
        for i, row in enumerate(centres):
            for j, col in enumerate(centres):
                if (i, j) in ((0, 0), (0, last), (last, 0)):
                    continue  # those corners are the finder patterns
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set_function(col + dx, row + dy, max(abs(dx), abs(dy)) != 1)
        self.draw_format_bits(0)  # reserves the area; redrawn once the mask is known
        if self.version >= 7:
            remainder = self.version
            for _ in range(12):
                remainder = (remainder << 1) ^ ((remainder >> 11) * 0x1F25)
            bits = (self.version << 12) | remainder
            for i in range(18):
                bit = (bits >> i) & 1 == 1
                a, b = size - 11 + i % 3, i // 3
                self.set_function(a, b, bit)
                self.set_function(b, a, bit)

    def draw_format_bits(self, mask: int) -> None:
        data = (_LEVEL_M_FORMAT_BITS << 3) | mask
        remainder = data
        for _ in range(10):
            remainder = (remainder << 1) ^ ((remainder >> 9) * 0x537)
        bits = ((data << 10) | remainder) ^ 0x5412

        def bit(i: int) -> bool:
            return (bits >> i) & 1 == 1

        size = self.size
        for i in range(6):
            self.set_function(8, i, bit(i))
        self.set_function(8, 7, bit(6))
        self.set_function(8, 8, bit(7))
        self.set_function(7, 8, bit(8))
        for i in range(9, 15):
            self.set_function(14 - i, 8, bit(i))
        for i in range(8):
            self.set_function(size - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set_function(8, size - 15 + i, bit(i))
        self.set_function(8, size - 8, True)  # the always-dark module

    def draw_codewords(self, codewords: list[int]) -> None:
        size = self.size
        total_bits = len(codewords) * 8
        index = 0
        right = size - 1
        while right >= 1:
            if right == 6:
                right = 5  # the vertical timing pattern is skipped whole
            upward = ((right + 1) & 2) == 0
            for vertical in range(size):
                row = size - 1 - vertical if upward else vertical
                for j in range(2):
                    col = right - j
                    if self.function[row][col] or index >= total_bits:
                        continue
                    self.dark[row][col] = (codewords[index >> 3] >> (7 - (index & 7))) & 1 == 1
                    index += 1
            right -= 2

    def apply_mask(self, mask: int) -> None:
        for row in range(self.size):
            for col in range(self.size):
                if self.function[row][col]:
                    continue
                if _MASKS[mask](row, col):
                    self.dark[row][col] = not self.dark[row][col]


_MASKS = (
    lambda i, j: (i + j) % 2 == 0,
    lambda i, j: i % 2 == 0,
    lambda i, j: j % 3 == 0,
    lambda i, j: (i + j) % 3 == 0,
    lambda i, j: (i // 2 + j // 3) % 2 == 0,
    lambda i, j: (i * j) % 2 + (i * j) % 3 == 0,
    lambda i, j: ((i * j) % 2 + (i * j) % 3) % 2 == 0,
    lambda i, j: ((i + j) % 2 + (i * j) % 3) % 2 == 0,
)
_FINDER_LIKE = ((1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1))


def _penalty(dark: list[list[bool]]) -> int:
    """The standard's mask penalty: long runs, 2x2 blocks, finder look-alikes,
    and an unbalanced dark/light ratio all make a code harder to read."""
    size = len(dark)
    score = 0
    lines = [list(row) for row in dark] + [[dark[r][c] for r in range(size)] for c in range(size)]
    for line in lines:
        run_colour, run_length = line[0], 0
        for module in line:
            if module == run_colour:
                run_length += 1
            else:
                if run_length >= 5:
                    score += 3 + (run_length - 5)
                run_colour, run_length = module, 1
        if run_length >= 5:
            score += 3 + (run_length - 5)
        as_bits = tuple(int(m) for m in line)
        for start in range(size - 10):
            if as_bits[start : start + 11] in _FINDER_LIKE:
                score += 40
    for row in range(size - 1):
        for col in range(size - 1):
            colour = dark[row][col]
            if colour == dark[row][col + 1] == dark[row + 1][col] == dark[row + 1][col + 1]:
                score += 3
    total = size * size
    dark_count = sum(sum(row) for row in dark)
    k = (abs(dark_count * 20 - total * 10) + total - 1) // total - 1
    return score + max(0, k) * 10


def encode(text: str) -> list[list[bool]]:
    """Encodes text (as UTF-8) into a QR code at error-correction level M.

    Args:
        text: What the code should hold - here, a URL.

    Returns:
        The module matrix, row by row, True for dark. No quiet zone; see
        svg_path for drawing one.

    Raises:
        QRCapacityError: If the text does not fit in version 10.
    """
    version, codewords = _codewords(text.encode("utf-8"))
    best: list[list[bool]] | None = None
    best_score = None
    for mask in range(8):
        grid = _Grid(version)
        grid.draw_function_patterns()
        grid.draw_codewords(codewords)
        grid.apply_mask(mask)
        grid.draw_format_bits(mask)
        score = _penalty(grid.dark)
        if best_score is None or score < best_score:
            best, best_score = grid.dark, score
    assert best is not None
    return best


def svg_path(matrix: list[list[bool]], quiet_zone: int = 4) -> dict[str, object]:
    """Describes a module matrix as one SVG path, ready to draw.

    One unit per module, so the browser scales it crisply with a viewBox
    rather than this choosing a pixel size.

    Args:
        matrix: The modules, from encode().
        quiet_zone: Light modules of margin on every side; 4 is the
            standard's minimum, and scanners rely on it.

    Returns:
        {"size": modules per side including the margin, "path": the SVG
        path data for every dark module}.
    """
    parts = []
    for row, line in enumerate(matrix):
        col = 0
        while col < len(line):
            if not line[col]:
                col += 1
                continue
            start = col
            while col < len(line) and line[col]:
                col += 1
            width = col - start
            parts.append(f"M{start + quiet_zone} {row + quiet_zone}h{width}v1h-{width}z")
    return {"size": len(matrix) + 2 * quiet_zone, "path": "".join(parts)}
