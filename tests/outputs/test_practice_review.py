"""The footage-review document for a practice session (experimental).

The review view plays the original recording with the skeleton, the ball,
running statistics and wall impacts drawn in the browser. Everything it
shows comes from `outputs.practice_review`; these tests hold it to the
session's own definitions: the running values at any moment are the
session summary computed over the hits up to that moment, and at the end
they are the session summary itself.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pytest

from outputs import practice_review as pr
from tests.outputs.practice_fixtures import PROCESSED, FakePose, FrameSource
from tests.outputs.practice_fixtures import build_session as fixture_session
from tracking.practice.events import HIT, WALL, PracticeEvent, Rally, SessionEvents
from tracking.practice.session import build_session, hit_to_wall, session_stats
from tracking.practice.strokes import PracticeStroke
from tracking.provenance import Provenance, Tagged
from tracking.strokes import (
    BACKHAND,
    BACKHAND_VOLLEY,
    FOREHAND,
    FOREHAND_VOLLEY,
    OVERHEAD,
    UNKNOWN,
    StrokeLabel,
)

REAL_SESSION = Path(
    os.environ.get(
        "RALLY_AI_REAL_PRACTICE_SESSION",
        r"%USERPROFILE%\Documents\rally-ai-agent-reports\overnight-2026-12-17"
        r"\practice-e2e\wall-clip_-0.2-20.0.practice.json",
    )
)
GAP = 4.0  # PracticeConfig().max_hit_gap, what the pipeline staged with
_SPEED = re.compile(r"speed|velocity|kmh|mph", re.IGNORECASE)
_NAMES = (FOREHAND, BACKHAND, FOREHAND_VOLLEY, BACKHAND_VOLLEY, OVERHEAD, UNKNOWN)
_PROVENANCES = (Provenance.MEASURED, Provenance.INTERPOLATED, Provenance.INFERRED)


# --------------------------------------------------------------------------
# Synthetic sessions, staged by the tracker's own build_session
# --------------------------------------------------------------------------


def _stroke(index: int, rng: random.Random) -> PracticeStroke:
    name = rng.choice(_NAMES)
    provenance = rng.choice(_PROVENANCES)
    label = StrokeLabel(
        index=index,
        stroke=Tagged(name, provenance, None if name == UNKNOWN else 0.7, "test"),
        spin=None,
        reason="synthetic",
    )
    side = rng.choice((None, "forehand", "backhand"))
    told = None if side is None else Tagged(side, Provenance.MEASURED, 0.6, "test")
    return PracticeStroke(label, told)


def synthetic_session(seed: int, hits: int = 40, orphan_wall: bool = True) -> dict:
    """A session with gaps between rallies, walls after most hits and one orphan wall."""
    rng = random.Random(seed)
    t = 1.0
    hit_events, walls = [], []
    if orphan_wall:
        walls.append(
            PracticeEvent(WALL, 0.5, 0.15, (600.0, 200.0), Provenance.INFERRED, 0.5, (), "w")
        )
    for _ in range(hits):
        t += rng.uniform(4.5, 8.0) if rng.random() < 0.15 else rng.uniform(0.9, 2.2)
        t = round(t, 4)
        xy = None if rng.random() < 0.2 else (rng.uniform(0, 1280), rng.uniform(300, 700))
        hit_events.append(
            PracticeEvent(HIT, t, 0.02, xy, rng.choice(_PROVENANCES), 0.5, ("kink",), "h")
        )
        if rng.random() < 0.8:
            wall_xy = None if rng.random() < 0.1 else (rng.uniform(0, 1280), rng.uniform(0, 300))
            walls.append(
                PracticeEvent(
                    WALL,
                    round(t + rng.uniform(0.3, 0.8), 4),
                    0.15,
                    wall_xy,
                    rng.choice(_PROVENANCES),
                    0.5,
                    ("slowest point",),
                    "w",
                )
            )
    rallies, current = [], []
    for index, hit in enumerate(hit_events):
        if current and hit.pts - hit_events[current[-1]].pts > GAP:
            rallies.append(current)
            current = []
        current.append(index)
    if current:
        rallies.append(current)
    rally_events = tuple(
        Rally(
            number,
            tuple(members),
            hit_events[members[0]].pts,
            round(hit_events[members[-1]].pts + rng.uniform(0.0, 1.4), 4),
            "ball lost",
        )
        for number, members in enumerate(rallies)
    )
    events = SessionEvents(tuple(hit_events), tuple(walls), (), (), rally_events)
    strokes = {index: _stroke(index, rng) for index in range(len(hit_events))}
    end = (hit_events[-1].pts if hit_events else 0.0) + 3.0
    return build_session(
        video={
            "name": "wall.mp4",
            "width": 1920,
            "height": 1080,
            "nominal_fps": 60.0,
            "duration": end,
            "range": [0.0, end],
            "processed_size": [1280, 720],
        },
        events=events,
        strokes=strokes,
        bounce_status={},
        positions={},
        ground={"mode": "none", "plane": None, "attempts": []},
        ball_quality={},
        player_quality={},
        audio={"read": False},
        models_used={},
        notes=[],
        max_hit_gap=GAP,
        unclassified_kept=10,
        tracks={
            "frame_size": [1280, 720],
            "clock": "pts",
            "player": {
                "source": "p",
                "max_interpolation_seconds": 0.6,
                "pts": [round(0.2 * k, 3) for k in range(int(end / 0.2) + 1)],
                "box": [[500.0, 300.0, 600.0, 600.0] for _ in range(int(end / 0.2) + 1)],
                "confidence": [0.9 for _ in range(int(end / 0.2) + 1)],
            },
            "ball": {
                "source": "b",
                "pts": [round(k / 60, 4) for k in range(int(end * 60))],
                "xy": [[640.0 + k % 50, 300.0] for k in range(int(end * 60))],
                "measured": [k % 5 != 0 for k in range(int(end * 60))],
            },
        },
    )


SEEDS = (1, 2, 3, 7, 11)


def _sessions():
    out = [synthetic_session(seed) for seed in SEEDS]
    out.append(synthetic_session(5, hits=1))
    out.append(synthetic_session(6, hits=0, orphan_wall=False))
    if REAL_SESSION.is_file():
        out.append(json.loads(REAL_SESSION.read_text(encoding="utf-8")))
    return out


def _truncated(session: dict, t: float) -> tuple[SessionEvents, dict]:
    """The session as if it had stopped at `t`: hits, walls and rally members up to then."""
    events, strokes = pr.events_from_session(session)
    hits = tuple(h for h in events.hits if h.pts <= t)
    kept = range(len(hits))
    rallies = tuple(
        Rally(r.index, tuple(i for i in r.hits if i in kept), r.start, r.end, r.ended)
        for r in events.rallies
        if any(i in kept for i in r.hits)
    )
    walls = tuple(w for w in events.walls if w.pts <= t)
    return (
        SessionEvents(hits, walls, (), (), rallies),
        {i: s for i, s in strokes.items() if i in kept},
    )


def _comparable(stats: dict) -> dict:
    """The summary's keys the running statistics carry."""
    return {
        "hits": stats["hits"],
        "hits_by_provenance": stats["hits_by_provenance"],
        "rallies": stats["rallies"],
        "longest": stats["hits_per_rally"]["longest"],
        "strokes": stats["strokes"],
        "sides": stats["sides"],
        "tempo_seconds": stats["tempo_seconds"],
    }


def _running(state: dict) -> dict:
    return {
        "hits": state["hits"],
        "hits_by_provenance": state["hits_by_provenance"],
        "rallies": state["rallies"],
        "longest": state["longest"],
        "strokes": state["strokes"],
        "sides": state["sides"],
        "tempo_seconds": state["tempo_seconds"],
    }


# --------------------------------------------------------------------------
# Reading a staged session back
# --------------------------------------------------------------------------


@pytest.mark.parametrize("session", _sessions(), ids=lambda s: str(len(s["hits"])))
def test_events_read_back_give_the_staged_summary(session):
    events, strokes = pr.events_from_session(session)
    again = session_stats(events, strokes, {}, GAP)
    staged = dict(session["stats"])
    staged.pop("position_m", None)
    assert again == staged


def test_a_session_without_stroke_entries_counts_them_as_absent():
    session = synthetic_session(3, hits=4)
    session["hits"][1]["stroke"] = None
    _, strokes = pr.events_from_session(session)
    assert sorted(strokes) == [0, 2, 3]


# --------------------------------------------------------------------------
# Running statistics: the summary, up to each moment
# --------------------------------------------------------------------------


@pytest.mark.parametrize("session", _sessions(), ids=lambda s: str(len(s["hits"])))
def test_running_values_at_every_hit_are_the_summary_up_to_it(session):
    doc = pr.review_document(session, video_url="/v.mp4")
    times = [h["pts"] for h in session["hits"]]
    for t in times + [t + 0.01 for t in times]:
        events, strokes = _truncated(session, t)
        expected = _comparable(session_stats(events, strokes, {}, GAP))
        assert _running(pr.stats_at(doc, t)) == expected, t


@pytest.mark.parametrize("session", _sessions(), ids=lambda s: str(len(s["hits"])))
def test_at_the_end_the_running_values_are_the_session_summary(session):
    doc = pr.review_document(session, video_url="/v.mp4")
    end = float(session["video"]["range"][1]) + 5.0
    assert _running(pr.stats_at(doc, end)) == _comparable(session["stats"])
    assert pr.stats_at(doc, end)["wall_rebounds"] == session["stats"]["wall_rebounds"]
    assert doc["summary"] == _comparable(session["stats"])


def test_before_the_first_hit_nothing_is_counted():
    session = synthetic_session(2)
    doc = pr.review_document(session, video_url="/v.mp4")
    state = pr.stats_at(doc, 0.0)
    assert state["hits"] == 0
    assert state["rallies"] == 0
    assert state["longest"] == 0
    assert state["current_rally"] is None and state["current_rally_hits"] == 0
    assert state["tempo_seconds"] is None
    assert set(state["strokes"].values()) == {0}
    assert state["active_seconds"] == 0.0
    assert state["impacts"] == 0


def test_current_rally_and_active_time():
    session = fixture_session()
    doc = pr.review_document(session, video_url="/v.mp4")
    inside = pr.stats_at(doc, 3.0)
    assert inside["current_rally"] == 0 and inside["current_rally_hits"] == 2
    assert inside["active_seconds"] == pytest.approx(1.0)
    between = pr.stats_at(doc, 5.0)
    assert between["current_rally"] is None and between["current_rally_hits"] == 0
    assert between["active_seconds"] == pytest.approx(2.0)
    end = pr.stats_at(doc, 9.0)
    assert end["active_seconds"] == pytest.approx(2.5)
    assert doc["active_seconds_total"] == pytest.approx(2.5)


def test_tempo_uses_only_gaps_inside_one_rally():
    session = synthetic_session(7)
    doc = pr.review_document(session, video_url="/v.mp4")
    events, _ = pr.events_from_session(session)
    first_of_second = events.rallies[1].hits[0]
    t = events.hits[first_of_second].pts
    before = pr.stats_at(doc, t - 0.001)["tempo_seconds"]
    at = pr.stats_at(doc, t)["tempo_seconds"]
    assert before == at  # a new rally's first hit adds no interval


# --------------------------------------------------------------------------
# Wall impacts
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_impacts_follow_the_sessions_own_hit_to_wall_rule(seed):
    session = synthetic_session(seed)
    events, _ = pr.events_from_session(session)
    links = pr.link_walls(events, GAP)
    durations = sorted(round(events.walls[w].pts - events.hits[h].pts, 4) for w, h in links.items())
    assert durations == sorted(hit_to_wall(events, GAP))


def test_impacts_are_the_walls_with_a_position_and_carry_their_hits_stroke():
    session = synthetic_session(3)
    doc = pr.review_document(session, video_url="/v.mp4")
    impacts = pr.records(doc["impacts"])
    walls = session["walls"]
    assert len(impacts) == sum(1 for w in walls if w["image_xy"] is not None)
    by_time = {round(w["pts"], 4): w for w in walls}
    for impact in impacts:
        wall = by_time[impact["t"]]
        assert impact["xy"] == [round(v) for v in wall["image_xy"]]
        assert impact["provenance"] == wall["provenance"]
        if impact["hit"] is None:
            assert impact["stroke"] == "no hit"
        else:
            hit = session["hits"][impact["hit"]]
            assert impact["stroke_name"] == hit["stroke"]["stroke"]["value"]
    orphan = next(i for i in impacts if i["t"] == 0.5)
    assert orphan["hit"] is None and orphan["stroke"] == "no hit"
    counts = doc["impact_counts"]
    assert counts["hits"] == len(session["hits"])
    assert counts["wall_rebounds"] == len(walls)
    assert counts["with_position"] == len(impacts)
    assert counts["linked_to_a_hit"] == sum(1 for i in impacts if i["hit"] is not None)
    assert counts["hits_with_an_impact"] == len({i["hit"] for i in impacts} - {None})


def test_stroke_groups_keep_unknown_as_its_own_category():
    assert pr.stroke_group(FOREHAND) == "forehand"
    assert pr.stroke_group(BACKHAND) == "backhand"
    assert pr.stroke_group(FOREHAND_VOLLEY) == "volley"
    assert pr.stroke_group(BACKHAND_VOLLEY) == "volley"
    assert pr.stroke_group(OVERHEAD) == "overhead"
    assert pr.stroke_group(UNKNOWN) == "unknown"
    assert pr.stroke_group("Unclear") == "unknown"
    assert pr.stroke_group(None) == "unknown"


def test_impacts_appear_in_time_and_are_counted_up_to_now():
    session = synthetic_session(11)
    doc = pr.review_document(session, video_url="/v.mp4")
    times = doc["impacts"]["t"]
    assert times == sorted(times)
    middle = times[len(times) // 2]
    assert pr.stats_at(doc, middle)["impacts"] == len(times) // 2 + 1


def test_without_wall_marks_impacts_are_image_space():
    doc = pr.review_document(synthetic_session(1), video_url="/v.mp4")
    assert doc["wall"]["space"] == "image"
    assert doc["wall"]["calibrated"] is False
    assert all(m is None for m in doc["impacts"]["wall_m"])
    assert "pixels" in doc["wall"]["note"]


# --------------------------------------------------------------------------
# Wall marks: metres on the wall
# --------------------------------------------------------------------------


def _corners_on_screen():
    """A 3 m x 2 m wall rectangle seen square-on: 200 px per metre, full-size frame."""
    return [[660, 900], [1260, 900], [1260, 500], [660, 500]]


def test_wall_corners_with_a_known_size_map_impacts_to_metres():
    session = synthetic_session(1)
    marks = {"image_size": [1920, 1080], "corners": _corners_on_screen(), "width_m": 3.0,
             "height_m": 2.0, "bottom_m": 0.5}  # fmt: skip
    plane, sentence = pr.wall_plane(marks, session)
    assert plane is not None, sentence
    assert "Wall marks" in sentence
    # The rectangle's top-left corner, in processed pixels (1280 / 1920 of full size).
    assert plane.place((660 * 2 / 3, 500 * 2 / 3)) == pytest.approx((0.0, 2.5), abs=1e-3)
    assert plane.place((960 * 2 / 3, 700 * 2 / 3)) == pytest.approx((1.5, 1.5), abs=1e-3)
    doc = pr.review_document(session, video_url="/v.mp4", wall_marks=marks)
    assert doc["wall"]["space"] == "metres"
    assert doc["wall"]["calibrated"] is True
    assert doc["wall"]["rectangle_m"] == [[0.0, 0.5], [3.0, 0.5], [3.0, 2.5], [0.0, 2.5]]
    placed = [i for i in pr.records(doc["impacts"]) if i["wall_m"] is not None]
    assert placed
    by_time = {round(w["pts"], 4): w for w in session["walls"]}
    for impact in placed:
        x, h = plane.place(tuple(by_time[impact["t"]]["image_xy"]))
        assert impact["wall_m"] == [round(x, 2), round(h, 2)]


def test_wall_marks_as_a_list_of_points():
    session = synthetic_session(1)
    corners = _corners_on_screen()
    metres = [[0, 0], [3, 0], [3, 2], [0, 2]]
    marks = {"marks": [{"image": c, "metres": m} for c, m in zip(corners, metres)]}
    plane, _ = pr.wall_plane(marks, session)
    assert plane.place((960 * 2 / 3, 900 * 2 / 3)) == pytest.approx((1.5, 0.0), abs=1e-3)


@pytest.mark.parametrize(
    "marks, words",
    [
        ({"corners": [[0, 0]] * 3, "width_m": 1, "height_m": 1}, "four corners"),
        ({"corners": [[0, 0], [1, 0], [1, 1], "x"], "width_m": 1, "height_m": 1}, "[x, y]"),
        ({"corners": _corners_on_screen(), "width_m": 0, "height_m": 1}, "positive"),
        ({"corners": _corners_on_screen(), "width_m": "a", "height_m": 1}, "positive"),
        ({"corners": _corners_on_screen(), "width_m": 1, "height_m": 1, "bottom_m": -1}, "bottom"),
        ({"marks": "nope"}, "marks"),
        ({"nothing": 1}, "corners"),
        ([1, 2], "object"),
        (
            {
                "image_size": [1280, 720],
                "corners": _corners_on_screen(),
                "width_m": 3,
                "height_m": 2,
            },
            "full-size",
        ),  # fmt: skip
        (
            {
                "marks": [
                    {"image": c, "metres": m}
                    for c, m in zip(
                        _corners_on_screen() + [[960, 700]],
                        [[0, 0], [3, 0], [3, 2], [0, 2], [2.9, 0.1]],
                    )
                ]
            },
            "disagree",
        ),  # fmt: skip
    ],
)
def test_bad_wall_marks_are_refused_with_a_reason(marks, words):
    session = synthetic_session(1)
    with pytest.raises(pr.PracticeReviewError) as caught:
        plane, sentence = pr.wall_plane(marks, session)
        if plane is None:
            raise pr.PracticeReviewError(sentence)
    assert words in str(caught.value)
    assert "Floor" not in str(caught.value)


def test_a_review_with_refused_wall_marks_stays_in_image_space_and_says_why():
    marks = {"corners": [[0, 0], [1, 0], [2, 0], [3, 0]], "width_m": 3, "height_m": 2}
    doc = pr.review_document(synthetic_session(1), video_url="/v.mp4", wall_marks=marks)
    assert doc["wall"]["space"] == "image"
    assert "Wall marks" in doc["wall"]["marks_problem"]


def test_an_impact_beyond_the_horizon_of_the_wall_plane_gets_no_metres():
    session = synthetic_session(1)
    marks = {"corners": [[660, 900], [1260, 900], [1160, 500], [760, 500]], "width_m": 3.0,
             "height_m": 2.0}  # fmt: skip
    plane, _ = pr.wall_plane(marks, session)
    assert plane is not None
    session["walls"] = [dict(session["walls"][1], image_xy=[640.0, -4000.0])]
    doc = pr.review_document(session, video_url="/v.mp4", wall_marks=marks)
    assert doc["impacts"]["wall_m"] == [None]


# --------------------------------------------------------------------------
# What the document holds, and what it never holds
# --------------------------------------------------------------------------


def test_the_document_never_names_a_speed():
    session = synthetic_session(2)
    session["hits"][0]["ball_speed_kmh"] = 120  # even if a future tracker staged one
    doc = pr.review_document(session, video_url="/v.mp4")
    text = json.dumps(doc)

    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    assert not [k for k in keys(doc) if _SPEED.search(str(k))]
    assert "120" not in text or "ball_speed" not in text


def test_the_document_describes_the_clock_frame_and_provenance():
    session = fixture_session()
    doc = pr.review_document(session, video_url="/media/x.mp4")
    assert doc["schema"] == pr.SCHEMA and doc["schema_version"] == pr.SCHEMA_VERSION
    assert doc["experimental"] is True
    assert doc["video_url"] == "/media/x.mp4"
    assert doc["frame_size"] == list(PROCESSED)
    assert doc["range"] == [0.0, 10.0]
    assert doc["rallies"][0] == {"index": 0, "start": 2.0, "end": 4.0, "hits": 3}
    hits = pr.records(doc["hits"])
    assert [h["t"] for h in hits] == [2.0, 2.8, 3.6, 7.0]
    assert hits[2]["xy"] is None and hits[2]["stroke"] == "unknown"
    assert hits[0]["provenance"] == "measured"
    assert hits[1]["side"] == "backhand" and hits[2]["side"] is None
    assert doc["skeleton"] == {"available": False}
    assert doc["stroke_share"]["unknown"] == 1 and doc["stroke_share"]["total"] == 4


def test_a_session_without_tracks_has_no_ball_window():
    session = fixture_session()
    del session["tracks"]
    doc = pr.review_document(session, video_url="/v.mp4")
    assert doc["frame_size"] == list(PROCESSED)
    assert doc["tracks"] is False
    window = pr.track_window(session, None, 0.0, 5.0)
    assert window["ball"] == {"t": [], "xy": [], "seen": []}


def test_a_session_that_is_not_one_is_refused():
    with pytest.raises(pr.PracticeReviewError):
        pr.review_document({"kind": "match"}, video_url="/v.mp4")


def test_an_hour_long_document_stays_small():
    session = synthetic_session(4, hits=2100)
    del session["tracks"]
    doc = pr.review_document(session, video_url="/v.mp4")
    size = len(json.dumps(doc, separators=(",", ":")))
    assert size < 700_000, size
    assert doc["payload_note"]


# --------------------------------------------------------------------------
# The skeleton: pose keyframes, computed once, served by time window
# --------------------------------------------------------------------------


def test_pose_runs_every_nth_frame_on_the_players_box_only(tmp_path):
    session = fixture_session()
    pose = FakePose()
    track = pr.build_pose_track(
        session, FrameSource(fps=30.0, size=PROCESSED), pose, "wall.mp4", pose_hz=10.0,
        scope="all",
    )  # fmt: skip
    # 30 fps, 10 Hz -> every 3rd frame; no box between 4.4 and 6.0 s.
    assert track.every_frames == 3
    assert len(track.pts) == len(range(0, 301, 3))
    no_box = [t for t, c in zip(track.pts, track.confidence) if not c.any()]
    assert no_box and all(4.4 < t < 6.0 for t in no_box)
    assert track.runs == len(pose.calls)
    assert track.no_box == len(no_box)
    assert track.keypoints.dtype == np.int16 and track.confidence.dtype == np.uint8
    found = next(i for i, c in enumerate(track.confidence) if c.any())
    assert track.confidence[found][0] == 10  # the unsure nose kept, at its own confidence
    assert track.confidence[found][1] == 90
    assert track.model == "fake-pose@1"


def test_pose_for_rallies_only_decodes_only_padded_rallies():
    session = fixture_session()
    frames = FrameSource(fps=30.0, size=PROCESSED)
    track = pr.build_pose_track(session, frames, FakePose(), "wall.mp4", pose_hz=15.0)
    assert frames.asked == [(1.0, 5.0, PROCESSED[0]), (6.0, 8.5, PROCESSED[0])]
    assert track.spans == [(1.0, 5.0), (6.0, 8.5)]
    assert min(track.pts) >= 1.0 and max(track.pts) <= 8.5


def test_pose_frames_where_the_model_finds_nobody_are_kept_empty():
    session = fixture_session()
    track = pr.build_pose_track(
        session, FrameSource(fps=30.0, size=PROCESSED), FakePose(none_every=2), "wall.mp4",
        pose_hz=30.0, scope="all",
    )  # fmt: skip
    assert track.found < track.runs
    empty = sum(1 for c in track.confidence if not c.any())
    assert empty == track.no_box + (track.runs - track.found)


def test_pose_progress_is_reported_as_stage_lines():
    lines = []
    pr.build_pose_track(
        fixture_session(), FrameSource(fps=30.0, size=PROCESSED), FakePose(), "wall.mp4",
        scope="all", progress=lines.append, progress_every=20,
    )  # fmt: skip
    assert lines and all(re.match(r"^\[pose \d{1,3}%\] ", line) for line in lines)


def test_pose_refuses_a_session_without_tracks_or_a_bad_scope():
    session = fixture_session()
    with pytest.raises(pr.PracticeReviewError, match="scope"):
        pr.build_pose_track(session, FrameSource(), FakePose(), "v", scope="some")
    with pytest.raises(pr.PracticeReviewError, match="pose_hz"):
        pr.build_pose_track(session, FrameSource(), FakePose(), "v", pose_hz=0)
    del session["tracks"]
    with pytest.raises(pr.PracticeReviewError, match="tracks"):
        pr.build_pose_track(session, FrameSource(), FakePose(), "v")


def test_a_session_with_no_rally_poses_nothing_for_rallies_only():
    session = fixture_session()
    session["rallies"] = []
    track = pr.build_pose_track(session, FrameSource(), FakePose(), "v")
    assert track.runs == 0 and len(track.pts) == 0


def test_pose_tracks_save_and_load(tmp_path):
    session = fixture_session()
    track = pr.build_pose_track(
        session, FrameSource(fps=30.0, size=PROCESSED), FakePose(), "wall.mp4", scope="all"
    )
    path = pr.save_pose_track(tmp_path / "review" / "pose.npz", track)
    loaded = pr.load_pose_track(path)
    assert np.array_equal(loaded.pts, track.pts)
    assert np.array_equal(loaded.keypoints, track.keypoints)
    assert np.array_equal(loaded.confidence, track.confidence)
    assert loaded.spans == track.spans and loaded.model == track.model
    assert loaded.every_frames == track.every_frames
    assert (loaded.runs, loaded.found, loaded.no_box) == (track.runs, track.found, track.no_box)
    doc = pr.review_document(session, video_url="/v.mp4", pose=loaded)
    skeleton = doc["skeleton"]
    assert skeleton["available"] is True
    assert skeleton["keyframes"] == len(track.pts)
    assert skeleton["min_keypoint_confidence"] == 0.3
    assert skeleton["max_gap_seconds"] == 0.25
    assert skeleton["limbs"] and skeleton["model"] == "fake-pose@1"


def test_a_damaged_pose_file_is_refused(tmp_path):
    bad = tmp_path / "pose.npz"
    bad.write_bytes(b"not a zip")
    with pytest.raises(pr.PracticeReviewError):
        pr.load_pose_track(bad)


def test_a_window_holds_the_ball_and_the_pose_just_beyond_its_ends():
    session = fixture_session()
    track = pr.build_pose_track(
        session, FrameSource(fps=30.0, size=PROCESSED), FakePose(), "wall.mp4", scope="all"
    )
    window = pr.track_window(session, track, 2.0, 3.0)
    assert window["start"] == 2.0 and window["end"] == 3.0
    ball = window["ball"]
    assert ball["t"] and min(ball["t"]) >= 2.0 - 0.25 and max(ball["t"]) <= 3.0 + 0.25
    assert len(ball["xy"]) == len(ball["t"]) == len(ball["seen"])
    assert all(isinstance(v, int) for pair in ball["xy"] for v in pair)
    pose = window["pose"]
    assert min(pose["t"]) >= 2.0 - 0.25 and max(pose["t"]) <= 3.0 + 0.25
    assert len(pose["kp"]) == len(pose["t"]) and len(pose["kp"][0]) == 17 * 2
    assert len(pose["c"][0]) == 17
    empty = pr.track_window(session, None, 2.0, 3.0)
    assert empty["pose"] == {"t": [], "kp": [], "c": []}


@pytest.mark.parametrize("start, end", [(3.0, 2.0), (0.0, 1000.0), (float("nan"), 1.0)])
def test_a_bad_window_is_refused(start, end):
    with pytest.raises(pr.PracticeReviewError):
        pr.track_window(fixture_session(), None, start, end)


def test_more_wall_mark_refusals_and_a_malformed_marks_file_in_a_review():
    session = synthetic_session(1)
    bad = {"corners": _corners_on_screen(), "width_m": 3, "height_m": 2, "bottom_m": "low"}
    with pytest.raises(pr.PracticeReviewError, match="bottom"):
        pr.wall_plane(bad, session)
    doc = pr.review_document(session, video_url="/v.mp4", wall_marks=[1, 2])
    assert doc["wall"]["space"] == "image"
    assert "object" in doc["wall"]["marks_problem"]


def test_rallies_close_together_are_posed_as_one_stretch():
    session = fixture_session()
    session["rallies"][1]["start"] = 4.5
    assert pr.pose_spans(session, "rallies") == [(1.0, 8.5)]
    assert pr.pose_spans(session, "all") == [(0.0, 10.0)]


class _Closing:
    """A frame source that skips frames unevenly and must be closed."""

    def __init__(self, times):
        self.times = times
        self.closed = False

    def __call__(self, _video, start, end, _width):
        from tests.outputs.practice_fixtures import Frame

        self.frames = iter(
            Frame(t, np.full((PROCESSED[1], PROCESSED[0], 3), 90, np.uint8))
            for t in self.times
            if start <= t <= end
        )
        return self

    def __iter__(self):
        return self.frames

    def close(self):
        self.closed = True


def test_an_uneven_frame_source_is_posed_at_the_next_frame_due_and_closed():
    session = fixture_session()
    source = _Closing([0.0, 0.03, 0.25, 0.26, 0.41, 0.5])
    track = pr.build_pose_track(session, source, FakePose(), "v", pose_hz=10.0,
                                scope="all")  # fmt: skip
    # Due at 0.0, 0.1 (taken at 0.25, which also covers 0.2), 0.3 (0.41), 0.5.
    assert list(track.pts) == [0.0, 0.25, 0.41, 0.5]
    assert source.closed
