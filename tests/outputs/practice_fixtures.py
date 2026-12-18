"""A small synthetic staged practice session, frames and fakes for the overlay tests.

Shaped like `tracking.practice.session.build_session`'s output with its
`tracks` block: tracked at 320x180 from a 640x360 recording of 10 s. Two
rallies (2.0-4.0 s, three hits; 7.0-7.5 s, one hit). The player is tracked
every 0.2 s except between 4.4 and 6.0 s; the ball is known from 1.9 to 4.0 s,
seen and bridged in turn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tracking.strokes import Pose

PROCESSED = (320, 180)
SOURCE = (640, 360)
BOX = [140.0, 60.0, 180.0, 170.0]


def _hit(index, pts, provenance, xy, stroke, stroke_provenance, side, rally):
    """One staged hit."""
    return {
        "pts": pts,
        "time_uncertainty": 0.02,
        "image_xy": xy,
        "provenance": provenance,
        "confidence": 0.8,
        "cues": ["kink"],
        "reason": "test",
        "audio_strength": None,
        "index": index,
        "rally": rally,
        "stroke": {
            "index": index,
            "stroke": {
                "value": stroke,
                "provenance": stroke_provenance,
                "confidence": 0.7,
                "source": "t",
            },
            "spin": None,
            "reason": "test",
            "pose_used": False,
            "side": None if side is None else {"value": side, "provenance": "measured"},
        },
        "bounce": "unknown",
        "position_m": None,
    }


def build_session(duration: float = 10.0) -> dict:
    """The synthetic session (see the module docstring)."""
    player_pts = [round(t, 3) for t in np.arange(0.0, duration + 1e-9, 0.2) if not 4.4 < t < 6.0]
    ball_pts = [round(1.9 + k / 30.0, 4) for k in range(64)]
    return {
        "kind": "practice_session",
        "format": 1,
        "video": {
            "path": "wall.mp4",
            "name": "wall.mp4",
            "width": SOURCE[0],
            "height": SOURCE[1],
            "duration": duration,
            "range": [0.0, duration],
            "processed_size": list(PROCESSED),
        },
        "hits": [
            _hit(0, 2.0, "measured", [160.0, 100.0], "Forehand", "measured", "forehand", 0),
            _hit(1, 2.8, "interpolated", [150.0, 100.0], "Backhand", "measured", "backhand", 0),
            _hit(2, 3.6, "inferred", None, "unknown", "inferred", None, 0),
            _hit(3, 7.0, "measured", [158.0, 98.0], "Forehand", "inferred", "forehand", 1),
        ],
        "rallies": [
            {
                "index": 0,
                "hits": 3,
                "hit_indexes": [0, 1, 2],
                "start": 2.0,
                "end": 4.0,
                "ended": "ball lost",
            },
            {
                "index": 1,
                "hits": 1,
                "hit_indexes": [3],
                "start": 7.0,
                "end": 7.5,
                "ended": "end of range",
            },
        ],
        "stats": {
            "sides": {"forehand": 2, "backhand": 1, "not told": 1},
            "strokes": {"Forehand": 2, "Backhand": 1, "unknown": 1},
        },
        "tracks": {
            "frame_size": list(PROCESSED),
            "clock": "video_pts",
            "player": {
                "source": "fake-person",
                "max_interpolation_seconds": 0.6,
                "pts": player_pts,
                "box": [list(BOX) for _ in player_pts],
                "confidence": [0.9 for _ in player_pts],
            },
            "ball": {
                "source": "fake-ball",
                "pts": ball_pts,
                "xy": [[100.0 + 2 * k, 80.0 - k] for k in range(len(ball_pts))],
                "measured": [k % 4 != 3 for k in range(len(ball_pts))],
            },
        },
    }


@dataclass
class Frame:
    """A decoded frame as the tracker's reader yields it."""

    pts: float
    image: np.ndarray


def frames(start, end, fps=30.0, size=SOURCE):
    """Grey frames at `fps` between `start` and `end` (the source's own size)."""
    out = []
    k = int(np.ceil(start * fps - 1e-9))
    while k / fps <= end + 1e-9:
        out.append(Frame(round(k / fps, 6), np.full((size[1], size[0], 3), 90, dtype=np.uint8)))
        k += 1
    return out


class FrameSource:
    """Serves synthetic frames and remembers what was asked."""

    def __init__(self, fps=30.0, size=SOURCE, empty=False):
        self.fps, self.size, self.empty = fps, size, empty
        self.asked = []

    def __call__(self, _video, start, end, width):
        self.asked.append((start, end, width))
        return iter([] if self.empty else frames(start, end, self.fps, self.size))


class FakePose:
    """A pose estimator: a stick figure inside the box; every `none_every`-th call finds nobody."""

    name = "fake-pose@1"

    def __init__(self, none_every=0, confidence=0.9):
        self.calls = []
        self.none_every = none_every
        self.confidence = confidence

    def estimate(self, image, box):
        self.calls.append((image.shape, tuple(box)))
        if self.none_every and len(self.calls) % self.none_every == 0:
            return None
        x0, y0, x1, y1 = box
        xs = np.linspace(x0, x1, 17)
        ys = np.linspace(y0, y1, 17)
        confidence = np.full(17, self.confidence)
        confidence[0] = 0.1  # the nose is never sure: never drawn
        return Pose(np.stack([xs, ys], axis=1), confidence)


class Recorder:
    """Stands in for media.FrameEncoder; keeps what it was given."""

    made: list = []

    def __init__(self, out, size, fps, settings, **kwargs):
        self.out, self.size, self.fps, self.kwargs = out, size, fps, kwargs
        self.frames: list[np.ndarray] = []
        self.closed = self.aborted = False
        Recorder.made.append(self)

    def write(self, frame):
        assert frame.shape[1] == self.size[0] and frame.shape[0] == self.size[1]
        self.frames.append(frame)

    def close(self):
        self.closed = True
        self.out.write_bytes(b"segment")

    def abort(self):
        self.aborted = True
