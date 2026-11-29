"""Composition, checked on synthetic frames - no video involved."""

from __future__ import annotations

import numpy as np
import pytest

from outputs import overlay
from outputs.timeline import Timeline, Value
from tests.outputs.conftest import fake_artifacts

SIZE = (360, 640, 3)


@pytest.fixture
def timeline(record):
    return Timeline(record, fake_artifacts())


def _grey():
    return np.full(SIZE, 90, dtype=np.uint8)


def test_compose_returns_a_new_frame_and_leaves_the_input_alone(timeline):
    frame = _grey()
    before = frame.copy()
    out = overlay.compose(frame, timeline.state(11.2), timeline)
    assert out.shape == SIZE and out.dtype == np.uint8
    assert np.array_equal(frame, before)
    assert not np.array_equal(out, frame)


def test_measured_markers_are_filled_and_interpolated_ones_are_rings():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    overlay.marker(image, (50, 50), 10, (255, 0, 0), "measured")
    overlay.marker(image, (150, 50), 10, (255, 0, 0), "interpolated")
    assert tuple(image[50, 50]) == (255, 0, 0)  # filled centre
    assert tuple(image[50, 150]) == (0, 0, 0)  # hollow centre
    assert image[50, 140:142].any()  # the ring itself
    broken = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay.marker(broken, (50, 50), 20, (255, 0, 0), "inferred")
    ring = [
        broken[int(50 + 20 * np.sin(a)), int(50 + 20 * np.cos(a))].any()
        for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ]
    assert any(ring) and not all(ring)  # dashed, not closed
    unknown = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay.marker(unknown, (50, 50), 20, (255, 0, 0), None)
    assert not (unknown[..., 0] > unknown[..., 1]).any()  # grey, not the player colour


def test_ball_is_drawn_where_the_timeline_says(timeline):
    state = timeline.state(10.5)
    assert state.ball is not None and state.ball.measured
    out = overlay.compose(_grey(), state, timeline)
    x, y = (int(round(v)) for v in state.ball.xy)
    assert tuple(out[y, x]) == timeline.config.ball_rgb


def test_styled_marks_provenance_in_text():
    assert overlay.styled(Value(54, "measured"), "54 mph") == "54 mph"
    assert overlay.styled(Value(54, "interpolated"), "54 mph") == "~54 mph"
    assert overlay.styled(Value(54, "inferred"), "54 mph") == "54 mph (inferred)"
    assert overlay.styled(Value(None), unknown="speed ?") == "speed ?"


def test_caption_marks_unknowns_and_unclear_strokes(timeline):
    serve = timeline.point_by_id("s1g1p1").shots[0]
    assert overlay.caption_text(serve) == (
        "Shot 1  |  Pat Host (inferred)  |  Serve  |  ~80 mph avg  |  In"
    )
    unclear = timeline.point_by_id("s1g1p2").shots[-1]
    text = overlay.caption_text(unclear)
    assert "stroke ?" in text and "(inferred)" not in text.split("|")[2]
    assert "speed ?" in text and "landing unseen" in text


def test_score_lines_count_unknowns(timeline):
    lines = [text for text, _ in overlay.score_lines(timeline.state(40.0), timeline)]
    assert "pts ?" in lines[0] and "pts ?" in lines[1]
    assert any("2 earlier point(s) this game not called" in line for line in lines)
    first = [text for text, _ in overlay.score_lines(timeline.state(10.5), timeline)]
    assert "games 0" in first[0] and "pts 0" in first[0] and "*" in first[0]
    assert overlay.score_lines(timeline.state(100.0), timeline) == []


def test_legend_states_ball_status_and_clock(record, timeline):
    lines = overlay.legend_lines(timeline.state(11.65))
    assert lines[1] == "ball: bridged (interpolated)"
    assert "PTS    11.650 s" in lines[2] and "not SwingVision" in lines[2]
    assert overlay.legend_lines(timeline.state(12.8))[1] == "ball: not tracked at this frame"
    assert "not available" in overlay.legend_lines(Timeline(record).state(10.0))[1]


def test_title_card_is_paper_with_dark_text():
    card = overlay.title_card((640, 360), ["Set 1  Game 1  Point 1", "Rally of 3 shot(s)"])
    assert card.shape == (360, 640, 3)
    assert tuple(card[5, 5]) == (244, 241, 234)
    assert (card.sum(axis=2) < 200).any()
