from __future__ import annotations

import numpy as np
import pytest

from outputs import artifacts as artifacts_module
from outputs.artifacts import BounceMark, chunk_indices, load_artifacts, match_bounce
from outputs.timeline import NotTrackedError, Timeline, outcome_text, project
from tests.outputs.conftest import HOMOGRAPHY, fake_artifacts, fake_chunk


@pytest.fixture
def timeline(record):
    return Timeline(record, fake_artifacts())


def test_a_match_without_its_own_tracking_is_refused(record):
    record.tracking = None
    with pytest.raises(NotTrackedError):
        Timeline(record)


def test_points_are_on_from_margin_to_outcome(timeline):
    config = timeline.config
    assert timeline.point_at(10.0 - config.point_margin_seconds - 0.01) is None
    assert timeline.point_at(9.0).view.point_id == "s1g1p1"
    tail = config.outcome_delay_seconds + config.outcome_seconds
    assert timeline.point_at(12.2 + tail).view.point_id == "s1g1p1"
    assert timeline.point_at(12.2 + tail + 0.01) is None
    # A folded fault starts its point.
    assert timeline.point_at(20.0).view.point_id == "s1g1p2"
    assert timeline.point_by_id("s1g2p1").start == 60.0
    assert timeline.point_by_id("nope") is None


def test_caption_follows_the_latest_hit_of_the_point(timeline):
    assert timeline.state(9.9).shot is None
    assert timeline.state(10.0).shot.shot_id == "a1s1"
    assert timeline.state(10.99).shot.shot_id == "a1s1"
    assert timeline.state(11.0).shot.shot_id == "a1s2"
    late = 12.2 + timeline.config.shot_caption_seconds + 0.01
    assert timeline.state(late).shot is None


def test_hitter_labels_age_out(timeline):
    state = timeline.state(11.3)
    assert [(s.shot_id, round(age, 2)) for s, age in state.hitter_labels] == [("a1s2", 0.3)]
    state = timeline.state(10.5)
    assert [s.shot_id for s, _ in state.hitter_labels] == ["a1s1"]


def test_bounce_shown_at_its_measured_time_or_from_the_next_hit(timeline):
    serve = timeline.point_by_id("s1g1p1").shots[0]
    assert serve.bounce_pts == 10.6 and serve.bounce_time == "measured"
    assert serve.bounce_image == (342.0, 128.4)
    assert [s.shot_id for s, _ in timeline.state(10.59).bounces] == []
    assert [s.shot_id for s, _ in timeline.state(10.6).bounces] == ["a1s1"]
    # The rally shot's bounce has no event: shown from 1 s after the hit, time inferred.
    rally = timeline.point_by_id("s1g1p1").shots[2]
    assert rally.bounce_pts is None and rally.bounce_time == "inferred"
    assert rally.shown_from == pytest.approx(13.2)
    assert rally.bounce_image == project(np.array(HOMOGRAPHY), (2.5, 20.0))
    placements = [s.shot_id for s in timeline.state(13.3).placements]
    assert placements == ["a1s1", "a1s2", "a1s3"]


def test_ball_trail_keeps_measured_and_bridged_apart(timeline):
    state = timeline.state(11.65)
    assert state.ball is not None and state.ball.measured is False
    assert any(p.measured for p in state.trail) and not all(p.measured for p in state.trail)
    assert state.trail[-1].pts <= 11.65
    lost = timeline.state(12.8)
    assert lost.ball is None and lost.ball_data is True


def test_no_ball_data_is_said(record):
    state = Timeline(record).state(10.0)
    assert state.ball_data is False and state.trail == () and state.ball is None


def test_outcome_lines_never_state_a_suggestion_as_fact(timeline):
    lines = {p.view.point_id: outcome_text(p, "Pat", "Opp") for p in timeline.points}
    assert lines["s1g1p1"] == "Point to Pat - tracker call, unconfirmed"
    assert lines["s1g1p2"] == "Winner not called - suggestion only: Opp"
    assert lines["s1g1p3"] == "Winner unknown - not called"
    assert lines["s1g1p4"] == "Point to Pat - confirmed in review"
    assert lines["s1g2p1"] == "Point to Opp - confirmed by footage check"
    # Not while the last ball is still in the air.
    assert timeline.state(12.5).outcome is None
    assert timeline.state(13.5).outcome.startswith("Point to Pat Host")


def test_project_handles_missing_and_behind_camera():
    assert project(None, (1.0, 1.0)) is None
    assert project(np.eye(3), None) is None
    assert project(np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1.0]]), (1.0, 1.0)) is None


def test_match_bounce_pairs_only_nearby_events_in_the_shot():
    marks = [
        BounceMark(1.5, (0.0, 10.0), None, "measured", 0.9),
        BounceMark(2.5, (0.2, 10.1), None, "measured", 0.9),
        BounceMark(1.6, (5.0, 15.0), None, "measured", 0.9),
    ]
    assert match_bounce(1.0, 2.0, (0.1, 10.0), marks).pts == 1.5
    assert match_bounce(1.0, 1.4, (0.1, 10.0), marks) is None
    assert match_bounce(1.0, None, (0.1, 10.0), marks).pts == 1.5
    assert match_bounce(1.0, 2.0, None, marks) is None
    assert match_bounce(1.0, 2.0, (9.0, 9.0), marks) is None


def test_load_artifacts_keeps_only_the_window_once(tmp_path):
    bounce = BounceMark(5.0, (1.0, 2.0), (3.0, 4.0), "measured", 0.8)
    chunks = {
        0: fake_chunk(0, 0.0, 6.0, np.arange(0.0, 6.0, 0.5), [bounce]),
        1: fake_chunk(1, 6.0, 12.0, np.arange(5.5, 12.0, 0.5), [bounce]),
    }

    class Store:
        def load_chunk(self, index):
            return chunks.get(index)

    windows = [
        {"index": 0, "start": 0.0, "end": 6.0},
        {"index": 1, "start": 6.0, "end": 12.0},
        {"index": 2, "start": 12.0, "end": 18.0},
    ]
    assert chunk_indices(windows, 4.0, 7.0) == [0, 1]
    found = load_artifacts(tmp_path, 4.0, 7.0, chunks=windows, store=Store())
    assert list(found.ball_pts) == [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
    assert len(found.bounces) == 1 and found.bounces[0].provenance == "measured"
    pts, xy, state = found.ball_between(4.4, 5.1)
    assert list(pts) == [4.5, 5.0] and xy.shape == (2, 2)
    events_only = load_artifacts(
        tmp_path, 4.0, 7.0, chunks=windows, include_ball=False, store=Store()
    )
    assert len(events_only.ball_pts) == 0 and len(events_only.bounces) == 1


def test_load_artifacts_without_checkpoints(tmp_path):
    assert load_artifacts(tmp_path / "missing", 0, 1) is None

    class Empty:
        def load_chunk(self, index):
            return None

    (tmp_path / "chunk_0000.pkl").write_bytes(b"")
    assert load_artifacts(tmp_path, 0, 1, store=Empty()) is None
    assert artifacts_module.work_folder_of({"run": {"work_folder": "w"}}).name == "w"
    assert artifacts_module.work_folder_of(None) is None
