"""A small synthetic match staged by the tracker, shaped like the real thing.

Two games. Game 1 (tracked player serving): a confident unconfirmed win, a
point with a folded first-serve fault and only a suggestion, a point with no
winner at all, and a point a person confirmed. Game 2 (opponent serving): a
point the footage check confirmed as lost. Times are seconds on the video's
own clock; the homography maps court metres to a 640x360 picture.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from swingvision_import.records import MatchRecord, PointRecord, SetRecord

HOST, GUEST = "Pat Host", "Opponent"
# court (x, y) metres -> pixels: x_px = 320 + 20x, y_px = 330 - 12y.
HOMOGRAPHY = [[20.0, 0.0, 320.0], [0.0, -12.0, 330.0], [0.0, 0.0, 1.0]]


def tag(value, provenance="measured", confidence=0.9, source=None):
    """A trace field."""
    return {"value": value, "provenance": provenance, "confidence": confidence, "source": source}


def shot_row(
    attempt,
    number,
    player,
    time,
    shot_type="rally",
    stroke="Forehand",
    result="In",
    hit=(0.0, -0.5),
    bounce=None,
    speed=None,
):
    """One emitted shot row, as `tracking["shots"]` holds it."""
    return {
        "point_number": attempt,
        "shot_number": number,
        "player": player,
        "shot_type": shot_type,
        "stroke": stroke,
        "result": result,
        "video_time": time,
        "hit_side": "near" if player == HOST else "far",
        "hit_zone": "deuce",
        "source_part": 0,
        "spin": None,
        "speed_mph": speed,
        "bounce_x": None if bounce is None else bounce[0],
        "bounce_y": None if bounce is None else bounce[1],
        "hit_x": None if hit is None else hit[0],
        "hit_y": None if hit is None else hit[1],
        "direction": None,
    }


def trace(row, provenance="measured"):
    """A shot trace for a row, every field tagged with `provenance`."""
    fields = {
        "player": tag(row["player"], "inferred", 0.6),
        "video_time": tag(row["video_time"], provenance),
        "shot_type": tag(row["shot_type"], "inferred", 0.6, "segment-v1"),
        "stroke": tag(row["stroke"], "measured", 0.8, "stroke-rules-v1"),
        "result": tag(row["result"], provenance, 0.5, "events-v1"),
        "hit_side": tag(row["hit_side"], provenance),
        "hit_zone": tag(row["hit_zone"], "interpolated", None),
    }
    if row["hit_x"] is not None:
        fields["hit_xy"] = tag([row["hit_x"], row["hit_y"]], "interpolated", None)
    if row["bounce_x"] is not None:
        fields["bounce_xy"] = tag([row["bounce_x"], row["bounce_y"]], provenance, 0.7)
    if row["speed_mph"] is not None:
        fields["speed_mph"] = tag(row["speed_mph"], "interpolated", 0.5, "events-v1")
    return {
        "point_number": row["point_number"],
        "shot_number": row["shot_number"],
        "event_index": 0,
        "pts": row["video_time"],
        "time_uncertainty": 0.03,
        "confidence": 0.8,
        "tracked": True,
        "fields": fields,
        "guesses": [],
        "notes": [],
    }


def attempt_block(number, rows, ending=None, folded=None, kind="served"):
    """One attempt's tracking block."""
    block = {
        "number": number,
        "kind": kind,
        "start": rows[0]["video_time"],
        "end": rows[-1]["video_time"],
        "server_side": "near",
        "server": rows[0]["player"],
        "serve_zone": "deuce",
        "zone_source": "feet",
        "second_serve": folded is not None,
        "fault": False,
        "confidence": 0.6,
        "reasons": [],
        "serve_estimate": None,
        "fault_kind": None,
        "shots": [trace(r) for r in rows],
    }
    if ending is not None:
        block["ending"] = ending
    if folded is not None:
        block["folded_fault"] = folded
    return block


def build_record() -> MatchRecord:
    """The synthetic tracked match (see module docstring)."""
    rows = {
        1: [
            shot_row(
                1, 1, HOST, 10.0, "first_serve", "Serve", "In", bounce=(1.0, 17.0), speed=80.0
            ),
            shot_row(
                1,
                2,
                GUEST,
                11.0,
                "first_return",
                "Backhand",
                "In",
                hit=(1.0, 24.0),
                bounce=(-2.0, 4.0),
                speed=40.0,
            ),
            shot_row(1, 3, HOST, 12.2, "rally", "Forehand", "In", bounce=(2.5, 20.0)),
        ],
        2: [shot_row(2, 1, HOST, 20.0, "first_serve", "Serve", "Net")],
        3: [
            shot_row(3, 1, HOST, 24.0, "second_serve", "Serve", "In"),
            shot_row(3, 2, GUEST, 25.0, "second_return", "Unclear", None, hit=None),
        ],
        4: [
            shot_row(4, 1, HOST, 30.0, "first_serve", "Serve", "In"),
            shot_row(4, 2, GUEST, 31.0, "first_return", "Forehand", "Out", bounce=(5.0, 2.0)),
        ],
        5: [shot_row(5, 1, HOST, 40.0, "first_serve", "Serve", "In", bounce=(0.5, 16.0))],
        6: [shot_row(6, 1, GUEST, 50.0, "rally", "Feed", None, hit=None)],
        7: [
            shot_row(7, 1, GUEST, 60.0, "first_serve", "Serve", "In"),
            shot_row(7, 2, HOST, 61.0, "first_return", "Backhand", "Out", bounce=(0.0, 25.0)),
        ],
    }
    seen = {
        "known": "seen",
        "call": "confident",
        "host_won": True,
        "basis": "seen",
        "reason": "the ending was seen",
        "readings": 2,
        "note": "",
    }
    blocks = {
        1: attempt_block(1, rows[1], seen),
        2: attempt_block(2, rows[2]),
        3: attempt_block(
            3,
            rows[3],
            {
                "known": "seen",
                "call": "suggestion",
                "host_won": False,
                "basis": "weak_reading",
                "reason": "leaning Out",
                "readings": 2,
                "note": "",
            },
            folded=attempt_block(2, rows[2]),
        ),
        4: attempt_block(
            4,
            rows[4],
            {
                "known": "unseen",
                "call": "unknown",
                "host_won": None,
                "basis": "",
                "reason": "",
                "readings": 0,
                "note": "",
            },
        ),
        5: attempt_block(5, rows[5], seen),
        6: attempt_block(6, rows[6], kind="excluded"),
        7: attempt_block(7, rows[7], {**seen, "host_won": False}),
    }
    blocks[1]["start"] = 10.0
    points = [
        PointRecord(
            1,
            1,
            True,
            True,
            "winner",
            True,
            needs_review=True,
            source_point_number=1,
            tracking=blocks[1],
        ),
        PointRecord(
            1,
            2,
            True,
            None,
            None,
            False,
            True,
            needs_review=True,
            source_point_number=3,
            tracking=blocks[3],
        ),
        PointRecord(
            1,
            3,
            True,
            None,
            None,
            True,
            needs_review=True,
            source_point_number=4,
            tracking=blocks[4],
        ),
        PointRecord(
            1,
            4,
            True,
            True,
            "ace",
            True,
            confirmed_by="human",
            source_point_number=5,
            tracking=blocks[5],
        ),
        PointRecord(
            2,
            1,
            False,
            False,
            "return_error",
            True,
            confirmed_by="footage",
            source_point_number=7,
            tracking=blocks[7],
        ),
    ]
    tracking = {
        "source": "assemble-v1",
        "producer": "independent-tracker",
        "summary": {"models": {"ball": "motion-ball-v1"}},
        "settings": {"host_name": HOST, "guest_name": GUEST},
        "video": {
            "path": "rec.mp4",
            "name": "rec.mp4",
            "checksum": "abc",
            "width": 640,
            "height": 360,
            "nominal_fps": 60.0,
            "duration": 70.0,
            "start_time": 0.0,
            "frame_count": 4200,
            "is_vfr": False,
        },
        "clock": {"kind": "pts", "offset_seconds": 0.0, "note": "video PTS"},
        "calibration": {"homography": HOMOGRAPHY, "image_size": [640, 360]},
        "run": {"work_folder": "work", "chunks": [{"index": 0, "start": 0.0, "end": 70.0}]},
        "score": {
            "sets": [
                {
                    "set_number": 1,
                    "games": 2,
                    "games_won": 1,
                    "games_lost": 1,
                    "source": "entered",
                    "complete": True,
                    "game_winners": ["host", "guest"],
                    "unknown_games": 0,
                }
            ]
        },
        "attempts": [blocks[n] for n in sorted(blocks)],
        "shots": [row for n in sorted(rows) for row in rows[n]],
    }
    return MatchRecord(
        date="2026-08-21",
        opponent=GUEST,
        result="W",
        pending_name="2026-08-21_Opponent.json",
        sets=[SetRecord(1, 1, 1, False, points)],
        import_notes=["a note"],
        tracking=tracking,
    )


@pytest.fixture
def record() -> MatchRecord:
    """A fresh synthetic tracked match."""
    return build_record()


def fake_artifacts():
    """Checkpoint-shaped artifacts: a ball path, two bounces, one net."""
    from outputs.artifacts import BounceMark, NetMark, TrackerArtifacts

    pts = np.round(np.arange(9.5, 13.0, 1 / 60), 6)
    xy = np.stack([300 + (pts - 9.5) * 50, 200 - (pts - 9.5) * 20], axis=1)
    state = np.ones(len(pts), dtype=np.int8)
    state[(pts > 11.5) & (pts < 11.7)] = 2  # bridged
    state[(pts > 12.5)] = 0  # unknown
    return TrackerArtifacts(
        start=0.0,
        end=70.0,
        ball_pts=pts,
        ball_xy=xy,
        ball_state=state,
        bounces=(
            BounceMark(10.6, (1.1, 16.8), (342.0, 128.4), "measured", 0.8, 0.02),
            BounceMark(31.5, (4.6, 2.3), (412.0, 302.4), "interpolated", 0.4, 0.05),
        ),
        nets=(NetMark(20.5, (320.0, 190.0), "measured", 0.7),),
        source="work",
    )


def fake_chunk(index, start, end, pts, bounces=(), nets=()):
    """A checkpoint-like chunk result for `load_artifacts`' store."""
    pts = np.asarray(pts, dtype=float)
    ball = SimpleNamespace(
        frame_pts=pts,
        image_xy=np.stack([pts, pts * 2], axis=1),
        state=np.ones(len(pts), dtype=np.int8),
    )
    return SimpleNamespace(
        window=SimpleNamespace(index=index, start=start, end=end),
        ball=ball,
        bounces=tuple(bounces),
        nets=tuple(nets),
    )
