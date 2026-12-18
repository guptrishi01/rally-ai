"""Footage review for a tracked match (experimental): the document and its running figures.

The page plays the full recording and, on the video's own clock, shows the
match up to the frame on screen and a court map of where shots landed. This
is what it reads. Built on the raw export (so reviewer corrections and
provenance come through exactly as review and the export see them), it must
hold to the project's rules: a physics estimate is never a seen bounce, a
point with no confirmed winner shows none, and a match imported from
SwingVision is refused.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from outputs import match_review as mr
from outputs import timeline
from tests.outputs.conftest import GUEST, HOMOGRAPHY, HOST

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"

URL = "/api/pending/2026-08-21_Opponent.json/footage-review/video"


def _doc(record, **kwargs):
    return mr.review_document(record, video_url=URL, **kwargs)


def _shot(doc, ident):
    shots = mr.records(doc["shots"])
    return next(s for s in shots if s["id"] == ident)


# --- the document --------------------------------------------------------------


def test_the_document_names_itself_experimental_and_the_video(record):
    doc = _doc(record)
    assert doc["schema"] == mr.SCHEMA and doc["experimental"] is True
    assert doc["video"]["url"] == URL and doc["video"]["name"] == "rec.mp4"
    assert doc["video"]["duration"] == 70.0 and doc["video"]["fps"] == 60.0
    assert doc["players"] == {"host": HOST, "guest": GUEST}
    assert doc["calibration"] == {"homography": HOMOGRAPHY, "image_size": [640, 360]}
    assert doc["court"]["origin"]  # the export's own coordinate frame, stated
    json.dumps(doc)  # JSON-ready


def test_a_match_imported_from_swingvision_is_refused(record):
    record.tracking = None
    with pytest.raises(timeline.NotTrackedError, match="own tracking"):
        _doc(record)


def test_points_carry_a_winner_only_when_a_person_or_the_footage_confirmed_it(record):
    points = mr.records(_doc(record)["points"])
    assert [p["id"] for p in points] == ["s1g1p1", "s1g1p2", "s1g1p3", "s1g1p4", "s1g2p1"]
    # p1 has the tracker's confident call but nobody confirmed it: no winner.
    assert [p["winner"] for p in points] == [None, None, None, True, False]
    assert [p["status"] for p in points] == [
        "unconfirmed",
        "suggestion",
        "unknown",
        "confirmed_human",
        "confirmed_footage",
    ]
    assert [p["server"] for p in points] == ["host"] * 4 + ["guest"]
    assert points[0]["start"] == 10.0 and points[0]["end"] >= 12.2
    assert points[1]["first_serve_in"] is False and points[1]["second_serve_in"] is True


def test_shots_come_from_the_export_with_their_provenance(record):
    doc = _doc(record)
    shots = mr.records(doc["shots"])
    assert len(shots) == 12
    serve = _shot(doc, "a1s1")
    assert serve["host"] is True and serve["stroke_group"] == "serve"
    assert serve["bounce"] == [1.0, 17.0] and serve["bounce_provenance"] == "measured"
    assert serve["landing"] is None and serve["point"] == 0
    unclear = _shot(doc, "a3s2")
    assert unclear["host"] is False and unclear["stroke_group"] == "unknown"
    assert unclear["bounce"] is None and unclear["bounce_provenance"] is None
    # The folded first-serve fault belongs to its point, as a fault.
    fault = _shot(doc, "a2s1")
    assert fault["point"] == 1 and fault["role"] == "fault"
    # A ball fed between points belongs to no point.
    feed = _shot(doc, "a6s1")
    assert feed["point"] == -1 and feed["role"] == "between_points"
    assert speed_never_travels(doc)


def speed_never_travels(doc) -> bool:
    """No key carries a speed and no speed unit appears (the page says none is shown)."""

    def keys(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                yield key
                yield from keys(inner)
        elif isinstance(value, list):
            for inner in value:
                yield from keys(inner)

    text = json.dumps(doc)
    return not any("speed" in k for k in keys(doc)) and "mph" not in text and "km/h" not in text


def test_an_estimated_landing_is_never_a_seen_bounce(record):
    attempt3 = next(a for a in record.tracking["attempts"] if a["number"] == 3)
    attempt3["shots"][1]["fields"]["landing_xy"] = {
        "value": [3.0, 5.5],
        "provenance": "inferred",
        "confidence": None,
        "source": "physics-v1",
    }
    # And one where a bounce WAS seen: the estimate must not replace it.
    attempt1 = next(a for a in record.tracking["attempts"] if a["number"] == 1)
    attempt1["shots"][2]["fields"]["landing_xy"] = {
        "value": [0.0, 0.0],
        "provenance": "inferred",
        "confidence": None,
        "source": "physics-v1",
    }
    doc = _doc(record)
    estimated = _shot(doc, "a3s2")
    assert estimated["bounce"] is None and estimated["bounce_provenance"] is None
    assert estimated["landing"] == [3.0, 5.5]
    seen = _shot(doc, "a1s3")
    assert seen["bounce"] == [2.5, 20.0] and seen["landing"] is None
    assert doc["counts"]["seen_bounces"] == 6 and doc["counts"]["estimated_landings"] == 1


def test_reviewer_corrections_are_applied_as_review_sees_them(record):
    from swingvision_import import corrections

    corrections.correct_shots(
        record,
        1,
        [
            {"op": "edit", "shot": "p1s3", "values": {"stroke": "Backhand"}},
            {"op": "delete", "shot": "p1s2", "kind": "false"},
        ],
        by="human",
        now=lambda: "2026-12-18T00:00:00+00:00",
    )
    doc = _doc(record)
    ids = [s["id"] for s in mr.records(doc["shots"]) if s["point"] == 0]
    assert ids == ["a1s1", "a1s3"]
    edited = _shot(doc, "a1s3")
    assert edited["stroke"] == "Backhand" and edited["stroke_provenance"] == "user_entered"
    assert edited["correction"] == "edited"
    assert doc["counts"]["corrected_shots"] == 1


# --- running figures ------------------------------------------------------------


def test_before_the_first_point_nothing_has_happened(record):
    now = mr.stats_at(_doc(record), 5.0)
    assert now["points_started"] == 0 and now["current_point"] is None
    assert now["shots"] == 0 and now["rally_shots"] == 0
    assert now["confirmed"] == {"won": 0, "lost": 0, "awaiting": 0}
    assert now["bounces"] == {"seen": 0, "estimated": 0}


def test_mid_point_the_figures_follow_the_frame(record):
    now = mr.stats_at(_doc(record), 11.5)
    assert now["points_started"] == 1 and now["current_point"] == "s1g1p1"
    # The rally counts its serve, as the export's rally_length does.
    assert now["shots"] == 2 and now["rally_shots"] == 2
    assert now["strokes"] == {
        "serve": 1,
        "forehand": 0,
        "backhand": 0,
        "volley": 0,
        "overhead": 0,
        "unknown": 0,
    }
    assert now["serve"] == {"first_in": 1, "first_out": 0, "first_unknown": 0}
    assert now["bounces"]["seen"] == 2
    # Point 1 is not over, and its winner is not confirmed anyway.
    assert now["confirmed"] == {"won": 0, "lost": 0, "awaiting": 0}


def test_between_points_there_is_no_current_point(record):
    now = mr.stats_at(_doc(record), 18.0)
    assert now["current_point"] is None and now["rally_shots"] == 0
    assert now["confirmed"] == {"won": 0, "lost": 0, "awaiting": 1}


def test_a_folded_fault_counts_as_a_first_serve_out(record):
    now = mr.stats_at(_doc(record), 24.5)
    assert now["serve"] == {"first_in": 1, "first_out": 1, "first_unknown": 0}
    assert now["current_point"] == "s1g1p2"


def test_at_the_end_the_figures_are_the_summary(record):
    doc = _doc(record)
    end = mr.stats_at(doc, math.inf)
    assert end == doc["summary"] == mr.stats_at(doc, 1e9)
    assert end["points_started"] == 5 and end["shots"] == 11
    assert end["confirmed"] == {"won": 1, "lost": 1, "awaiting": 3}
    assert end["serve"] == {"first_in": 3, "first_out": 1, "first_unknown": 0}
    # The tracked player's strokes only: four serves (one a fault), a forehand, a backhand.
    assert end["strokes"] == {
        "serve": 5,
        "forehand": 1,
        "backhand": 1,
        "volley": 0,
        "overhead": 0,
        "unknown": 0,
    }


def test_the_running_figures_agree_with_the_tables_at_every_shot(record):
    doc = _doc(record)
    shots = mr.records(doc["shots"])
    points = mr.records(doc["points"])
    for shot in shots:
        now = mr.stats_at(doc, shot["t"])
        assert now["shots"] == sum(1 for s in shots if s["point"] >= 0 and s["t"] <= shot["t"])
        assert now["points_started"] == sum(1 for p in points if p["start"] <= shot["t"])


def test_stroke_groups():
    assert mr.stroke_group("Serve", "first_serve") == "serve"
    assert mr.stroke_group("Forehand", "second_serve") == "serve"
    assert mr.stroke_group("Forehand Volley", "rally") == "volley"
    assert mr.stroke_group("Overhead", "rally") == "overhead"
    assert mr.stroke_group("Backhand", "rally") == "backhand"
    assert mr.stroke_group("Unclear", "rally") == "unknown"
    assert mr.stroke_group(None, None) == "unknown"


def test_a_match_with_no_calibration_has_no_projection(record):
    del record.tracking["calibration"]
    doc = _doc(record)
    assert doc["calibration"] is None
    assert "picture" in " ".join(doc["not_measured"])


# --- a point with no start time (R3-X4) -----------------------------------------


def _without_start(doc, index):
    """The document with one point's start (and end) time missing."""
    doc = json.loads(json.dumps(doc))
    doc["points"]["start"][index] = None
    doc["points"]["end"][index] = None
    return doc


def test_a_point_with_no_start_time_is_counted_apart_not_from_zero(record):
    whole = _doc(record)
    doc = _without_start(whole, 1)
    before = mr.stats_at(doc, 5.0)
    assert before["points_started"] == 0 and before["current_point"] is None
    assert before["points_no_time"] == 1
    end = mr.stats_at(doc, math.inf)
    assert end["points_started"] == whole["summary"]["points_started"] - 1
    assert end["points_no_time"] == 1
    # It is in no running figure: neither served nor finished.
    served = sum(end["serve"].values())
    assert served == sum(whole["summary"]["serve"].values()) - 1
    assert sum(end["confirmed"].values()) == sum(whole["summary"]["confirmed"].values()) - 1
    assert whole["summary"]["points_no_time"] == 0


def test_a_point_with_an_end_but_no_start_is_still_left_out(record):
    doc = _doc(record)
    doc = json.loads(json.dumps(doc))
    doc["points"]["start"][0] = None
    now = mr.stats_at(doc, math.inf)
    assert now["points_no_time"] == 1
    assert sum(now["confirmed"].values()) == sum(doc["summary"]["confirmed"].values()) - 1


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the browser's figures")
def test_the_browser_counts_the_same_figures_with_and_without_start_times(record, tmp_path):
    whole = _doc(record)
    docs = [whole, _without_start(whole, 1), _without_start(whole, 0)]
    times = [0.0, 5.0, 11.5, 18.0, 24.5, 1e9]
    source = (_FRONTEND / "match" / "matchReviewMath.ts").read_text(encoding="utf-8")
    assert "from './matchReviewApi'" in source
    (tmp_path / "math.ts").write_text(
        source.replace("from './matchReviewApi'", "from './matchReviewApi.ts'"), encoding="utf-8"
    )
    (tmp_path / "matchReviewApi.ts").write_text(
        f"export const STROKE_GROUPS = {json.dumps(list(mr.STROKE_GROUPS))}\n", encoding="utf-8"
    )
    (tmp_path / "docs.json").write_text(json.dumps(docs), encoding="utf-8")
    script = (
        "import { readFileSync } from 'node:fs';"
        f"const docs = JSON.parse(readFileSync({json.dumps(str(tmp_path / 'docs.json'))}, 'utf8'));"
        f"const m = await import({json.dumps((tmp_path / 'math.ts').as_uri())});"
        f"console.log(JSON.stringify(docs.map((d) => {json.dumps(times)}"
        ".map((t) => m.matchStatsAt(d, t)))))"
    )
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if done.returncode != 0 and "Unknown file extension" in done.stderr:
        pytest.skip("this Node cannot load TypeScript directly")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [[mr.stats_at(d, t) for t in times] for d in docs]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the browser's rule")
def test_the_caption_finds_the_latest_shot_even_when_times_are_not_in_order(tmp_path):
    """Critic round 3 (R3-X7): the caption binary-searched shot times, which
    a shot with no time or a shot added in review leaves out of order."""
    source = (_FRONTEND / "match" / "matchReviewMath.ts").read_text(encoding="utf-8")
    (tmp_path / "math.ts").write_text(
        source.replace("from './matchReviewApi'", "from './matchReviewApi.ts'"), encoding="utf-8"
    )
    (tmp_path / "matchReviewApi.ts").write_text("export const STROKE_GROUPS = []", "utf-8")
    #            0     1     2    3     4    5 (between points)  6 (added late, earlier time)
    times = [10.0, None, 12.0, 30.0, 31.0, 33.0, 11.0]
    point = [0, 0, 0, 1, 1, -1, 0]
    asked = [9.0, 10.5, 11.5, 12.5, 30.5, 34.0]
    script = (
        f"const m = await import({json.dumps((tmp_path / 'math.ts').as_uri())});"
        f"console.log(JSON.stringify({json.dumps(asked)}.map((t) => "
        f"m.lastShotAtOrBefore({json.dumps(times)}, {json.dumps(point)}, t))))"
    )
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if done.returncode != 0 and "Unknown file extension" in done.stderr:
        pytest.skip("this Node cannot load TypeScript directly")
    assert done.returncode == 0, done.stderr
    # Nothing yet; shot 0; the added shot 6 (11.0 s); shot 2; shot 3; shot 4
    # (the 33.0 s ball is between points and never captioned).
    assert json.loads(done.stdout) == [-1, 0, 6, 2, 3, 4]
    draw = (_FRONTEND / "match" / "matchDraw.ts").read_text(encoding="utf-8")
    assert "lastShotAtOrBefore(s.t, s.point, t)" in draw
