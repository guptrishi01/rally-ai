"""A small synthetic match staged by the tracker, for correction and benchmark tests.

Two points, as the tracker stages them:

* tracker point 1 - Host serves from the near end, deuce side: serve,
  return, rally ball, and the Guest's forehand lands out (Host wins);
* tracker points 2 and 3 - Host's first serve faults (point 2), then the
  second serve (point 3) is returned into the net (Host wins). The fault
  folds into point 3, so the staged point's source number is 3.

Plus one attempt the tracker set aside as not a point (number 9).
"""

from __future__ import annotations

from dataclasses import asdict

from swingvision_import import reconstruct
from swingvision_import.corrections import TRACKER_RULES
from swingvision_import.raw import RawShotRow
from swingvision_import.records import MatchRecord

HOST = "Host"
GUEST = "Guest"
# Court metres -> image pixels: x right, y away from the camera.
HOMOGRAPHY = [[50.0, 0.0, 960.0], [0.0, -40.0, 1000.0], [0.0, 0.0, 1.0]]


def _row(point, shot, player, shot_type, stroke, result, t, side, zone=None) -> dict:
    """One tracker shot row."""
    return asdict(
        RawShotRow(
            point_number=point,
            shot_number=shot,
            player=player,
            shot_type=shot_type,
            stroke=stroke,
            result=result,
            video_time=t,
            hit_side=side,
            hit_zone=zone,
        )
    )


def rows() -> list[dict]:
    """The tracker's shot rows."""
    return [
        _row(1, 1, HOST, "first_serve", "Serve", "In", 10.0, "near", "deuce"),
        _row(1, 2, GUEST, "first_return", "Forehand", "In", 11.0, "far"),
        _row(1, 3, HOST, "in_play", "Backhand", "In", 12.0, "near"),
        _row(1, 4, GUEST, "in_play", "Forehand", "Out", 13.0, "far"),
        _row(2, 1, HOST, "first_serve", "Serve", "Out", 20.0, "near", "ad"),
        _row(3, 1, HOST, "second_serve", "Serve", "In", 25.0, "near", "ad"),
        _row(3, 2, GUEST, "second_return", "Unclear", "Net", 26.0, "far"),
    ]


def tracked_record(*, calls: str = "confident", pending_name: str = "m.json") -> MatchRecord:
    """The match, staged as the tracker stages one.

    Args:
        calls: The winner call every point carries ("confident",
            "suggestion" or "unknown"); a non-confident point is staged
            with no winner, as the tracker stages it.
        pending_name: The staged file's name.

    Returns:
        The record.
    """
    shot_rows = rows()
    result = reconstruct.reconstruct_all(
        [RawShotRow(**row) for row in shot_rows], HOST, **TRACKER_RULES
    )
    spans = {1: (10.0, 13.0), 3: (20.0, 26.0)}
    for set_record in result.sets:
        for point in set_record.points:
            number = point.source_point_number
            point.tracking = {
                "number": number,
                "kind": "served",
                "ending": {"call": calls, "host_won": point.point_won, "reason": "test"},
            }
            if calls != "confident":
                point.point_won = None
                point.point_end_type = None
            point.tracking["start"], point.tracking["end"] = spans[number]
    attempts = [
        {"number": 1, "kind": "served", "start": 10.0, "end": 13.0},
        {"number": 2, "kind": "served", "start": 20.0, "end": 20.0},
        {"number": 3, "kind": "served", "start": 25.0, "end": 26.0},
        {"number": 9, "kind": "excluded", "start": 50.0, "end": 50.0},
    ]
    return MatchRecord(
        date="2026-08-21",
        opponent=GUEST,
        result="W",
        pending_name=pending_name,
        sets=result.sets,
        tracking={
            "producer": "independent-tracker",
            "shots": shot_rows,
            "settings": {"host_name": HOST, "guest_name": GUEST},
            "attempts": attempts,
            "range": [0.0, 100.0],
            "video": {
                "path": "",
                "name": "match.mp4",
                "checksum": "abc123",
                "width": 1920,
                "height": 1080,
                "nominal_fps": 50.0,
                "start_time": 0.0,
            },
            "calibration": {"homography": HOMOGRAPHY, "image_size": [1920, 1080]},
            "dead_time": {"active": [[0.0, 60.0]]},
            "ends": {"swaps": []},
        },
    )
