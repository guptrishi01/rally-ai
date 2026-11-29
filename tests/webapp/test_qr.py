"""Tests for webapp/qr.py, checked by an independent decoder.

A QR encoder that only checks itself proves nothing - a misplaced format
bit produces a matrix that looks fine and scans as nothing. So every
encoding here is drawn as an image and read back with OpenCV's decoder,
which shares no code with webapp/qr.py.
"""

from __future__ import annotations

import pytest

from webapp.qr import QRCapacityError, encode, svg_path

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _decode(matrix: list[list[bool]]) -> str:
    """Renders a matrix with a quiet zone and decodes it with OpenCV.

    OpenCV ships two detectors; the classic one occasionally fails to
    *locate* a valid code with long uniform runs, so either succeeding
    counts - both are independent of the encoder under test.
    """
    modules = np.array(matrix, dtype=np.uint8)
    image = np.pad(np.where(modules == 1, 0, 255).astype(np.uint8), 4, constant_values=255)
    image = cv2.resize(image, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
    decoded = cv2.QRCodeDetector().detectAndDecode(image)[0]
    if not decoded and hasattr(cv2, "QRCodeDetectorAruco"):
        decoded = cv2.QRCodeDetectorAruco().detectAndDecode(image)[0]
    return decoded


@pytest.mark.parametrize(
    "text",
    [
        "http://192.168.1.23:5000/mobile#code=48210937",
        "http://10.0.0.5/mobile#code=00000001",
        "a",
        "Rally AI " * 6,
        "".join(chr(65 + (i * 7) % 26) for i in range(150)),  # version 8: two block groups
        "".join(chr(97 + (i * 5) % 26) for i in range(200)),  # version 10
    ],
)
def test_an_independent_decoder_reads_back_exactly_what_was_encoded(text):
    assert _decode(encode(text)) == text


def test_the_smallest_version_that_fits_is_chosen():
    assert len(encode("hi")) == 21  # version 1
    # A real pairing URL lands at version 3 or 4: small modules a phone
    # camera reads easily off a laptop screen.
    assert len(encode("http://192.168.100.200:5000/mobile#code=48210937")) <= 33


def test_text_beyond_version_10_is_refused_rather_than_truncated():
    with pytest.raises(QRCapacityError):
        encode("x" * 214)


def test_utf8_text_round_trips():
    assert _decode(encode("café")) == "café"


def test_svg_path_adds_the_quiet_zone_and_draws_runs():
    matrix = [[True, True, False], [False, False, False], [False, True, False]]
    drawn = svg_path(matrix, quiet_zone=4)
    assert drawn["size"] == 11
    assert drawn["path"] == "M4 4h2v1h-2zM5 6h1v1h-1z"
