"""The chunk span in the tracker's progress message (rehearsal 2026-12-09:
a clip whose first frame is at -0.30 s read "Tracking chunk 1/2 (-0-150s)")."""

from tracking.pipeline import chunk_span


def test_a_chunk_starting_just_before_zero_reads_from_zero():
    assert chunk_span(-0.30, 150.0) == "0-150s"


def test_an_ordinary_chunk_is_shown_in_whole_seconds():
    assert chunk_span(150.0, 210.4) == "150-210s"


def test_minus_zero_never_appears():
    assert chunk_span(-0.0, -0.2) == "0-0s"
