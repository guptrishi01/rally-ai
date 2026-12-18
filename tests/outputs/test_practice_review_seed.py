"""The footage-review behaviour check's seeded session agrees with the definitions.

The behaviour check (e2e/dashboard.json, `webkit-practice-review`) seeks the
page to `SEEK` and expects the counters `EXPECTED_AT` names. This holds those
strings to `outputs.practice_review.stats_at` on the very session the seed
writes, so the page is checked against the definitions, not against itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from e2e import practice_review_seed as seed
from outputs import media
from outputs import practice_review as pr


def _ffmpeg() -> bool:
    try:
        media.ffmpeg_exe()
    except media.MediaError:
        return False
    return True


def test_the_expected_counters_are_stats_at_the_seek_time():
    doc = pr.review_document(seed.session(), video_url="/v")
    now = pr.stats_at(doc, seed.SEEK)
    tempo = now["tempo_seconds"]
    strokes, sides = now["strokes"], now["sides"]
    volleys = strokes["Forehand Volley"] + strokes["Backhand Volley"]
    shown = {
        "hits": str(now["hits"]),
        "rally": f"{now['current_rally_hits']} hits",
        "rallies": str(now["rallies"]),
        "longest": f"{now['longest']} hits",
        "tempo": f"{tempo['median']:.2f} s median (IQR {tempo['iqr']:.2f} s, n {tempo['n']})",
        "active": f"0:{int(now['active_seconds']):02d}",
        "impacts": f"{now['impacts']} impacts drawn · {now['wall_rebounds']} rebounds staged",
        "strokes": (
            f"forehand {strokes['Forehand']} · backhand {strokes['Backhand']} · volley "
            f"{volleys} · overhead {strokes['Overhead']} · unknown {strokes['unknown']}"
        ),
        "sides": (
            f"forehand {sides['forehand']} · backhand {sides['backhand']} · not told "
            f"{sides['not told']}"
        ),
    }
    assert shown == seed.EXPECTED_AT
    assert now["hits_by_provenance"]["inferred"] == 0  # so the page shows no "(inferred)"


def test_the_behaviour_check_asks_for_exactly_these_values():
    steps = json.loads((Path(__file__).parents[2] / "e2e" / "dashboard.json").read_text("utf-8"))
    step = next(s for s in steps["steps"] if s["name"] == "webkit-practice-review")
    text = json.dumps(step, ensure_ascii=False)
    for key, value in seed.EXPECTED_AT.items():
        assert f"stat-{key}" in text and value in text, key
    assert str(seed.SEEK) in text


@pytest.mark.skipif(not _ffmpeg(), reason="ffmpeg not available")
def test_the_seed_writes_a_tracked_session_with_a_skeleton(tmp_path):
    sid = seed.seed(tmp_path / "media")
    folder = tmp_path / "media" / "practice" / sid
    info = media.probe(folder / seed.VIDEO)
    assert (info.width, info.height, info.video_codec) == (320, 180, "h264")
    track = pr.load_pose_track(folder / "review" / "skeleton.npz")
    assert track.found == track.runs > 0
    staged = json.loads(next((folder / "session").iterdir()).read_text())
    doc = pr.review_document(staged, video_url="/v", pose=track)
    assert doc["summary"]["hits"] == 5 and doc["impact_counts"]["with_position"] == 3
