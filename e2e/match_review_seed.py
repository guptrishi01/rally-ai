"""A small staged, tracked match for the match footage-review behaviour check.

The record is `tests/outputs/conftest.py`'s `build_record` (five points, one
feed between points, six seen bounces, one point confirmed by a person and
one by the footage check), staged under its own name with one physics-v1
landing estimate added on a shot whose bounce was not seen. Its recording is
a 70 s 320x180 H.264 test pattern (H.264 because Playwright's WebKit on
Windows decodes it and not VP8/VP9/HEVC), written into the match's own media
folder, where `webapp.match_video.tracked_video` looks.

`EXPECTED_AT` is what the page must show after seeking to `SEEK`;
`tests/outputs/test_match_review_seed.py` holds it to `stats_at` so the
behaviour check and the definitions cannot drift apart.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from outputs import media
from swingvision_import.records import MatchRecord
from swingvision_import.review import save_pending

PENDING_NAME = "2026-12-18_Footage-Review.json"
VIDEO = "rec.mp4"
SIZE = (320, 180)
DURATION = 70.0
SEEK = 25.5

# The figures at SEEK: two points started (the second ended at 25.0), the
# estimate on the return hit at 25.0 drawn, no winner confirmed yet.
EXPECTED_AT = {
    "points": "2 of 5",
    "rally": "between points",
    "shots": "6 of 11",
    "serve": "1 in of 2 seen (50%)",
    "won": "none confirmed yet; 2 awaiting review",
    "seen": 3,
    "estimated": 1,
    "strokes": {
        "serve": 3,
        "forehand": 1,
        "backhand": 0,
        "volley": 0,
        "overhead": 0,
        "unknown": 0,
    },
}


def record() -> MatchRecord:
    """The staged match: the shared fixture plus one landing estimate."""
    from tests.outputs.conftest import build_record

    staged = build_record()
    staged.pending_name = PENDING_NAME
    staged.date = "2026-12-18"
    staged.opponent = "Footage Review"
    staged.tracking["video"].update(
        {"path": VIDEO, "name": VIDEO, "width": SIZE[0], "height": SIZE[1], "nominal_fps": 10.0}
    )
    attempt3 = next(a for a in staged.tracking["attempts"] if a["number"] == 3)
    attempt3["shots"][1]["fields"]["landing_xy"] = {
        "value": [-2.0, 4.0],
        "provenance": "inferred",
        "confidence": None,
        "source": "physics-v1",
    }
    return staged


def write_video(path: Path) -> None:
    """A 70 s 320x180 H.264 test pattern at 10 frames a second."""
    subprocess.run(
        [
            media.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=s={SIZE[0]}x{SIZE[1]}:r=10:d={DURATION:g}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ],
        check=True,
    )  # fmt: skip


def seed(pending_dir: Path, media_dir: Path) -> str:
    """Stages the match and writes its recording into its media folder.

    Args:
        pending_dir: The seeded app's pending-review folder.
        media_dir: The seeded app's media folder.

    Returns:
        The staged file's name.
    """
    staged = record()
    path = save_pending(staged, pending_dir)
    folder = media_dir / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    write_video(folder / VIDEO)
    return path.name
