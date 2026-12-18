"""Tests for the optional floor calibration of a practice session."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tracking.calibrate import CalibrationResult
from tracking.practice import ground as g
from tracking.provenance import Provenance

from . import practice_scenes as S
from .conftest import exact_calibration


def _floor_point(x, distance_from_wall):
    """A floor point in the player's frame: x along the wall, y = distance from it."""
    return np.array([x, S.WALL_Y - distance_from_wall, 0.0])


def _marks(corners):
    """Floor marks at the given (x, distance-from-wall) corners, clicked through the camera."""
    out = []
    for x, y in corners:
        pixel = S.project(_floor_point(x, y))[0]
        out.append(g.FloorMark((float(pixel[0]), float(pixel[1])), (x, y), f"{x},{y}"))
    return out


TAPE = [(-1.0, 4.0), (1.0, 4.0), (1.0, 7.0), (-1.0, 7.0)]


def test_floor_marks_place_the_feet_in_metres():
    plane, said = g.plane_from_floor_marks(_marks(TAPE), S.SIZE, 1.0)
    assert plane is not None and "fitted from 4 marks" in said
    assert plane.provenance is Provenance.USER_ENTERED and plane.residual_m < 1e-6
    feet = S.project(_floor_point(0.3, 6.0))[0]
    assert plane.place(tuple(feet)) == pytest.approx((0.3, 6.0), abs=1e-3)
    # Processed at half size, the same point at half the pixels lands in the same place.
    half, _ = g.plane_from_floor_marks(_marks(TAPE), S.SIZE, 0.5)
    assert half.place(tuple(feet * 0.5)) == pytest.approx((0.3, 6.0), abs=1e-3)
    # Above the horizon nothing on the floor maps there.
    assert plane.place((640.0, -5000.0)) is None
    data = plane.to_dict()
    assert data["mode"] == g.MODE_FLOOR_MARKS and len(data["to_floor"]) == 3


def test_floor_marks_that_cannot_work_are_refused_with_a_reason():
    marks = _marks(TAPE)
    assert "at least 4" in g.plane_from_floor_marks(marks[:3], S.SIZE, 1.0)[1]
    line = _marks([(-1.0, 4.0), (0.0, 4.0), (1.0, 4.0), (2.0, 4.0)])
    assert "one line" in g.plane_from_floor_marks(line, S.SIZE, 1.0)[1]
    wrong = marks[:3] + [g.FloorMark(marks[3].image, (-3.0, 9.0))] + _marks([(0.0, 5.0)])
    plane, said = g.plane_from_floor_marks(wrong, S.SIZE, 1.0, max_residual_m=0.01)
    assert plane is None and "disagree" in said
    plane, said = g.plane_from_floor_marks(marks, S.SIZE, 1.0, marked_size=(1920, 1080))
    assert plane is None and "full-size frame" in said


def test_reading_floor_marks(tmp_path):
    marks, size = g.read_floor_marks(
        {"image_size": [1280, 720], "marks": [{"image": [1, 2], "metres": [3, 4], "name": "a"}]}
    )
    assert marks == (g.FloorMark((1.0, 2.0), (3.0, 4.0), "a"),) and size == (1280, 720)
    assert g.read_floor_marks({"marks": []}) == ((), None)
    for bad, message in [
        ({}, "marks"),
        ({"marks": [5]}, "not an object"),
        ({"marks": [{"image": [1, 2]}]}, "metres"),
        ({"marks": [], "image_size": [1]}, "image_size"),
    ]:
        with pytest.raises(ValueError, match=message):
            g.read_floor_marks(bad)
    path = tmp_path / "marks.json"
    path.write_text(json.dumps({"marks": [{"image": [1, 2], "metres": [3, 4]}]}))
    assert len(g.load_floor_marks(path)[0]) == 1
    path.write_text("{nope")
    with pytest.raises(ValueError, match="not valid JSON"):
        g.load_floor_marks(path)
    path.write_text("[1]")
    with pytest.raises(ValueError, match="JSON object"):
        g.load_floor_marks(path)


def test_find_ground_tries_each_source_in_turn(camera):
    calibration = exact_calibration(camera)
    size = calibration.image_size
    bad_marks = (_marks(TAPE)[:2], None)
    found = g.find_ground(
        size,
        1.0,
        floor_marks=bad_marks,
        keypoints=lambda: CalibrationResult(None, "too few points."),
        automatic=lambda: CalibrationResult(calibration, None),
    )
    assert found.plane.mode == g.MODE_COURT_AUTO
    assert found.attempts[0].startswith("Floor marks:")
    assert found.attempts[1] == "Court keypoints: abstained - too few points."
    assert found.attempts[2] == "Automatic court calibration: used."
    # The court frame: the centre mark of the near baseline is the origin.
    centre = calibration.to_image(np.array([0.0, 0.0]))
    assert found.plane.place(tuple(centre)) == pytest.approx((0.0, 0.0), abs=1e-3)
    assert found.to_dict()["mode"] == g.MODE_COURT_AUTO

    def broken():
        raise RuntimeError("no frames")

    nothing = g.find_ground(size, 1.0, automatic=broken)
    assert nothing.plane is None and "could not be run (no frames)" in nothing.attempts[0]
    assert nothing.to_dict() == {"mode": "none", "plane": None, "attempts": list(nothing.attempts)}
    assert g.find_ground(size, 1.0).attempts == ()
    marked = g.find_ground(S.SIZE, 1.0, floor_marks=(_marks(TAPE), S.SIZE))
    assert marked.plane.mode == g.MODE_FLOOR_MARKS


# --------------------------------------------------------------------------
# What the positions are in, said the same way by every surface
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calibration", "expected"),
    [
        (None, "image space"),
        ({"mode": "none", "plane": None, "attempts": []}, "image space"),
        ({"mode": "floor_marks", "plane": {"mode": "floor_marks"}},
         "metres on the floor, from your floor marks"),
        ({"mode": "court_keypoints", "plane": {"mode": "court_keypoints"}},
         "metres on the court, from the court keypoints clicked by hand"),
        ({"mode": "court_auto", "plane": {"mode": "court_auto"}},
         "metres on the court, from automatic court calibration"),
        ({"mode": "court_auto", "plane": {"to_floor": []}},
         "metres on the court, from automatic court calibration"),
        ({"plane": {"mode": "something new"}}, "metres, from a floor calibration"),
    ],
)
def test_the_positions_statement_names_the_calibration_or_image_space(calibration, expected):
    from tracking.practice.positions import positions_statement

    assert positions_statement({"calibration": calibration}) == expected


def test_the_statement_reads_what_find_ground_records(tmp_path):
    from tracking.practice.positions import positions_statement

    none = g.find_ground(S.SIZE, 1.0)
    assert positions_statement({"calibration": none.to_dict()}) == "image space"
    marks = g.find_ground(
        S.SIZE, 1.0, (_marks([(-1, 4), (1, 4), (1, 6), (-1, 6)]), None)
    )
    assert marks.plane is not None
    assert positions_statement({"calibration": marks.to_dict()}).startswith("metres on the floor")
