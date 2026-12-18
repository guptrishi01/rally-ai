"""The match footage-review behaviour check's seeded match agrees with the definitions.

The behaviour check (e2e/dashboard.json, `webkit-match-review`) seeks the page
to `SEEK` and expects the figures `EXPECTED_AT` names. This holds those
strings to `outputs.match_review.stats_at` on the very record the seed
writes, so the page is checked against the definitions, not against itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from e2e import match_review_seed as seed
from outputs import match_review as mr
from outputs import media
from swingvision_import.review import load_pending


def _ffmpeg() -> bool:
    try:
        media.ffmpeg_exe()
    except media.MediaError:
        return False
    return True


def test_the_expected_figures_are_stats_at_the_seek_time():
    doc = mr.review_document(seed.record(), video_url="/v")
    now = mr.stats_at(doc, seed.SEEK)
    served = now["serve"]["first_in"] + now["serve"]["first_out"]
    current = doc["points"]["id"].index(now["current_point"]) if now["current_point"] else None
    shown = {
        "points": f"{now['points_started']} of {doc['counts']['points']}",
        "rally": "between points"
        if current is None
        else f"{now['rally_shots']} shot{'' if now['rally_shots'] == 1 else 's'} so far "
        f"(set {doc['points']['set'][current]}, game {doc['points']['game'][current]})",
        "shots": f"{now['shots']} of {doc['counts']['shots']}",
        "serve": f"{now['serve']['first_in']} in of {served} seen "
        f"({round(100 * now['serve']['first_in'] / served)}%)",
        "won": f"none confirmed yet; {now['confirmed']['awaiting']} awaiting review",
        "seen": now["bounces"]["seen"],
        "estimated": now["bounces"]["estimated"],
        "strokes": {k: v for k, v in now["strokes"].items()},
    }
    assert shown == seed.EXPECTED_AT


def test_the_seeded_match_has_an_estimated_landing_and_no_confirmed_winner_yet():
    doc = mr.review_document(seed.record(), video_url="/v")
    assert doc["counts"]["estimated_landings"] == 1
    # The estimate is the shot hit just before SEEK, so the video draws it.
    shots = doc["shots"]
    at = next(t for t, v in zip(shots["t"], shots["landing"]) if v)
    assert 0 <= seed.SEEK - at <= 1.5
    assert mr.stats_at(doc, seed.SEEK)["confirmed"]["won"] == 0


@pytest.mark.skipif(not _ffmpeg(), reason="needs ffmpeg (imageio-ffmpeg)")
def test_seed_writes_the_staged_match_and_its_video(tmp_path: Path):
    pending, media_dir = tmp_path / "pending", tmp_path / "media"
    name = seed.seed(pending, media_dir)
    assert name == seed.PENDING_NAME
    record = load_pending(pending / name)
    assert record.tracking["video"]["name"] == seed.VIDEO
    video = media_dir / Path(name).stem / seed.VIDEO
    assert video.stat().st_size > 1000
