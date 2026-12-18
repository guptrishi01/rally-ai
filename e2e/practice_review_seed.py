"""A small tracked practice session for the footage-review behaviour check.

Written into the seeded server's media folder as a received, tracked
practice session (`webapp/practice.py`'s layout): `item.json`, an 8 s
320x180 H.264 video drawn by ffmpeg's test source (H.264 because the
Playwright WebKit build on Windows decodes it and not VP8/VP9), the staged
session built by the tracker's own `build_session` (so its summary is the
real one), and a skeleton computed by `practice_review.build_pose_track`
with a stick-figure estimator on drawn frames - no pose model, no decoding.

`EXPECTED_AT` is what the page must show after seeking to `SEEK`;
`tests/outputs/test_practice_review_seed.py` holds it to `stats_at` so the
behaviour check and the definitions cannot drift apart.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from outputs import media
from outputs import practice_review as review
from tracking.practice.events import HIT, WALL, PracticeEvent, Rally, SessionEvents
from tracking.practice.session import build_session
from tracking.practice.strokes import PracticeStroke
from tracking.provenance import Provenance, Tagged
from tracking.strokes import BACKHAND, FOREHAND, UNKNOWN, Pose, StrokeLabel

SESSION_ID = "2026-12-18_wall_5eed0a01"
VIDEO = "wall.mp4"
SIZE = (320, 180)
DURATION = 8.0
SEEK = 2.5
BOX = (130.0, 50.0, 190.0, 170.0)

# hit time, image xy, provenance, stroke, side, rally
_HITS = (
    (1.0, (160.0, 120.0), "measured", FOREHAND, "forehand", 0),
    (2.0, (150.0, 118.0), "measured", BACKHAND, "backhand", 0),
    (3.1, None, "inferred", UNKNOWN, "forehand", 0),
    (6.0, (158.0, 121.0), "measured", FOREHAND, "forehand", 1),
    (6.9, (155.0, 119.0), "interpolated", UNKNOWN, None, 1),
)
# rebound time, image xy (None: placed in time only)
_WALLS = ((1.4, (160.0, 40.0)), (2.45, (150.0, 45.0)), (3.5, None), (6.4, (170.0, 50.0)))
_RALLY_ENDS = (3.8, 7.4)

# What the page shows at SEEK (two hits of rally 1, one rebound drawn so far
# plus the one at 2.45 s), as the counters' text.
EXPECTED_AT = {
    "hits": "2",
    "rally": "2 hits",
    "rallies": "1",
    "longest": "2 hits",
    "tempo": "1.00 s median (IQR 0.00 s, n 1)",
    "active": "0:01",
    "impacts": "2 impacts drawn · 2 rebounds staged",
    "strokes": "forehand 1 · backhand 1 · volley 0 · overhead 0 · unknown 0",
    "sides": "forehand 1 · backhand 1 · not told 0",
}


def _event(kind: str, pts: float, xy, provenance: str) -> PracticeEvent:
    return PracticeEvent(kind, pts, 0.02, xy, Provenance(provenance), 0.7, ("kink",), "seeded")


def session() -> dict:
    """The staged session, built by the tracker's own `build_session`."""
    hits = tuple(_event(HIT, t, xy, prov) for t, xy, prov, *_ in _HITS)
    walls = tuple(_event(WALL, t, xy, "inferred" if xy is None else "measured") for t, xy in _WALLS)
    rallies = tuple(
        Rally(
            number,
            tuple(i for i, h in enumerate(_HITS) if h[5] == number),
            min(h[0] for h in _HITS if h[5] == number),
            end,
            "ball lost",
        )
        for number, end in enumerate(_RALLY_ENDS)
    )
    strokes = {}
    for index, (_t, _xy, _prov, name, side, _rally) in enumerate(_HITS):
        label = StrokeLabel(
            index,
            Tagged(name, Provenance.MEASURED, None if name == UNKNOWN else 0.8, "seeded"),
            None,
            "seeded",
        )
        told = None if side is None else Tagged(side, Provenance.MEASURED, 0.7, "seeded")
        strokes[index] = PracticeStroke(label, told)
    player_pts = [round(0.2 * k, 3) for k in range(int(DURATION / 0.2) + 1)]
    ball_pts = [round(k / 30.0, 4) for k in range(15, int(7.6 * 30))]
    return build_session(
        video={
            "name": VIDEO,
            "width": SIZE[0],
            "height": SIZE[1],
            "nominal_fps": 30.0,
            "duration": DURATION,
            "range": [0.0, DURATION],
            "processed_size": list(SIZE),
        },
        events=SessionEvents(hits, walls, (), (), rallies),
        strokes=strokes,
        bounce_status={},
        positions={},
        ground={"mode": "none", "plane": None, "attempts": []},
        ball_quality={},
        player_quality={},
        audio={"read": False},
        models_used={"pose": "seeded-stick-figure"},
        notes=["Seeded for the behaviour check."],
        max_hit_gap=4.0,
        unclassified_kept=10,
        tracks={
            "frame_size": list(SIZE),
            "clock": "the video's own presentation timestamps, seconds",
            "player": {
                "source": "seeded",
                "max_interpolation_seconds": 0.6,
                "pts": player_pts,
                "box": [list(BOX) for _ in player_pts],
                "confidence": [0.9 for _ in player_pts],
            },
            "ball": {
                "source": "seeded",
                "pts": ball_pts,
                "xy": [
                    [160.0 + 40 * np.sin(t * 2.0), 40.0 + 70 * abs(np.cos(t))] for t in ball_pts
                ],
                "measured": [k % 6 != 5 for k in range(len(ball_pts))],
            },
        },
    )


class _Frame:
    def __init__(self, pts: float) -> None:
        self.pts = pts
        self.image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)


class _StickFigure:
    """A pose estimator that answers a standing figure inside the box, swaying."""

    name = "seeded-stick-figure"

    def __init__(self) -> None:
        self.calls = 0

    def estimate(self, image, box):
        self.calls += 1
        x0, y0, x1, y1 = box
        cx, w, h = (x0 + x1) / 2, x1 - x0, y1 - y0
        sway = 6 * np.sin(self.calls / 4)
        rows = [0.05, 0.03, 0.03, 0.05, 0.05, 0.22, 0.22, 0.38, 0.38, 0.5, 0.5,
                0.55, 0.55, 0.75, 0.75, 0.97, 0.97]  # fmt: skip
        sides = [0, -0.1, 0.1, -0.15, 0.15, -0.3, 0.3, -0.42, 0.42, -0.45, 0.5,
                 -0.18, 0.18, -0.2, 0.2, -0.22, 0.22]  # fmt: skip
        points = np.array([[cx + s * w + sway * r, y0 + r * h] for s, r in zip(sides, rows)])
        return Pose(points, np.full(17, 0.9))


def _frames(_video, start: float, end: float, _width):
    k = int(np.ceil(start * 30 - 1e-9))
    while k / 30 <= end + 1e-9:
        yield _Frame(round(k / 30, 6))
        k += 1


def write_video(path: Path) -> None:
    """An 8 s 320x180 H.264 test pattern (decodes in Chromium and WebKit)."""
    subprocess.run(
        [
            media.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=s={SIZE[0]}x{SIZE[1]}:r=30:d={DURATION:g}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ],
        check=True,
    )  # fmt: skip


def seed(media_dir: Path) -> str:
    """Writes the session under `<media_dir>/practice/<SESSION_ID>/`.

    Args:
        media_dir: The seeded app's media folder.

    Returns:
        The session id.
    """
    folder = media_dir / "practice" / SESSION_ID
    (folder / "session").mkdir(parents=True, exist_ok=True)
    write_video(folder / VIDEO)
    staged = session()
    (folder / "session" / "wall_0.0-8.0.practice.json").write_text(
        json.dumps(staged, indent=2), encoding="utf-8"
    )
    item = {
        "session_id": SESSION_ID,
        "kind": "practice",
        "date": "2026-12-18",
        "note": "e2e footage review",
        "video": VIDEO,
        "bytes": (folder / VIDEO).stat().st_size,
        "sha256": "",
        "received_at": "2026-12-18T00:00:00+00:00",
        "prepared_by": "phone",
        "jobs": {},
    }
    (folder / "item.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
    track = review.build_pose_track(staged, _frames, _StickFigure(), VIDEO, scope="all")
    review.save_pose_track(folder / "review" / "skeleton.npz", track)
    return SESSION_ID
