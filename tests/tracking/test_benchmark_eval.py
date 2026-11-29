"""Tests for scoring the tracker against the human benchmark (benchmark_eval.py)."""

from __future__ import annotations

import json

import pytest

from swingvision_import import corrections
from tests.swingvision_import.tracked_match import GUEST, HOST, tracked_record
from tests.tracking.benchmark_helpers import config, view
from tracking import benchmark, benchmark_eval

STAMP = "2026-11-27T10:00:00+00:00"


@pytest.fixture
def labelled(tmp_path):
    """A label file with ball, window and point labels on the synthetic match."""
    record = tracked_record()
    tracker = view(record)
    settings = config(tmp_path)
    data = benchmark.new_label_file(
        record,
        tracker,
        benchmark.sample_match(tracker, settings),
        split="test",
        config=settings,
        created=STAMP,
    )
    return record, tracker, data


def _sample(data, kind, **stratum):
    return next(
        s
        for s in data["samples"]
        if s["kind"] == kind and all(s["stratum"].get(k) == v for k, v in stratum.items())
    )


def test_matching_is_nearest_first_and_one_to_one():
    labels = [{"pts": 0.96}, {"pts": 1.04}]
    tracker = [{"pts": 1.03}, {"pts": 2.0}]
    assert benchmark_eval.match_events(labels, tracker, 2, 50.0) == [(1, 0)]
    assert benchmark_eval.match_events(labels, [], 2, 50.0) == []


def test_an_empty_label_file_scores_nothing_and_says_so(labelled):
    _, tracker, data = labelled
    report = benchmark_eval.score(data, tracker)
    assert report.tolerance_frames == 8  # round(0.15 x 50)
    assert report.ball["detected"].total == 0
    assert report.events["hit"].f1 is None
    assert report.points is None
    assert any("No complete window" in note for note in report.notes)
    assert "n/a" in "\n".join(report.lines())
    json.dumps(report.to_dict())


def test_ball_localisation_is_scored_by_end_and_tracker_state(labelled):
    _, tracker, data = labelled
    far = _sample(data, "ball_frame", tracker="confident", end="far")
    near = _sample(data, "ball_frame", end="near")
    none = _sample(data, "ball_frame", tracker="none")
    filled = benchmark.prefill(tracker, far)["ball"]
    benchmark.set_ball_label(
        data,
        tracker,
        far["id"],
        visibility="visible",
        x=filled["x"] + 3,
        y=filled["y"] + 4,
        by="me",
    )
    filled = benchmark.prefill(tracker, near)["ball"]
    benchmark.set_ball_label(
        data, tracker, near["id"], visibility="visible", x=filled["x"] + 30, y=filled["y"], by="me"
    )
    benchmark.set_ball_label(data, tracker, none["id"], visibility="visible", x=5, y=5, by="me")
    weak = _sample(data, "ball_frame", tracker="weak")
    benchmark.set_ball_label(data, tracker, weak["id"], visibility="not_visible", by="me")
    unsure = [s for s in data["samples"] if s["kind"] == "ball_frame"][-1]
    benchmark.set_ball_label(
        data, tracker, unsure["id"], visibility="not_visible", by="me", uncertain=True
    )
    report = benchmark_eval.score(data, tracker)
    ball = report.ball
    assert str(ball["detected"]) == "2/3 (67%)"
    assert str(ball["false_ball"]) == "1/1 (100%)"
    assert ball["error_px"]["all"].count == 2
    assert ball["error_px"]["by_end"]["far"].median == 5.0
    assert ball["error_px"]["by_end"]["near"].median == 30.0
    assert str(ball["within"]) == "1/2 (50%)"
    assert report.set_aside["ball"] == 1
    text = "\n".join(report.lines())
    assert "error px, far" in text and "Set aside as uncertain: ball 1" in text


def test_ball_labels_off_the_track_are_counted_not_scored(labelled):
    _, tracker, data = labelled
    sample = _sample(data, "ball_frame")
    benchmark.set_ball_label(data, tracker, sample["id"], visibility="not_visible", by="me")
    tracker.ball = None
    report = benchmark_eval.score(data, tracker)
    assert report.ball["not_covered"] == 1
    assert any("does not cover" in note for note in report.notes)


def test_events_are_scored_in_complete_windows_with_confusions(labelled):
    _, tracker, data = labelled
    rally = _sample(data, "rally")  # 9.0 - 14.5 s: tracker hits 10, 11, 12, 13; bounces 10.5, 11.6
    events = [
        {"kind": "hit", "pts": 10.02, "hitter": "host", "stroke": "Serve", "result": "in"},
        {"kind": "bounce", "pts": 10.5},
        {"kind": "hit", "pts": 11.0, "hitter": "host", "stroke": "Backhand", "result": "in"},
        {"kind": "hit", "pts": 11.6, "hitter": "host", "stroke": "Forehand"},  # tracker: bounce
        {
            "kind": "hit",
            "pts": 13.0,
            "hitter": "guest",
            "stroke": "Forehand",
            "result": "out",
            "uncertain": True,
        },
        {"kind": "bounce", "pts": 14.0},
        {"kind": "net", "pts": 14.2},
        {"kind": "hit", "pts": 12.0, "real": False, "really": "bounce"},
    ]
    benchmark.set_window_labels(
        data, tracker, rally["id"], events=events, point=None, complete=True, by="me"
    )
    gap = _sample(data, "gap")
    benchmark.set_window_labels(
        data, tracker, gap["id"], events=[], point=None, complete=False, by="me"
    )
    report = benchmark_eval.score(data, tracker)
    hit, bounce, net = (report.events[k] for k in ("hit", "bounce", "net"))
    # Hits: 10.02 and 11.0 found; 11.6 confused with a tracker bounce; 12.0
    # (rejected) leaves the tracker's 12.0 hit unmatched; 13.0 is uncertain.
    assert (hit.true_positives, hit.false_positives, hit.false_negatives) == (2, 1, 1)
    assert (bounce.true_positives, bounce.false_positives, bounce.false_negatives) == (1, 1, 1)
    assert (net.true_positives, net.false_negatives) == (0, 1)
    assert report.confusions == {"bounce->hit": 1}
    assert hit.timing_ms.count == 2
    assert hit.timing_ms.median == 10.0
    assert report.events["windows"] == 1
    assert hit.to_dict()["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    hitter, stroke, result = (report.attributes[k] for k in ("hitter", "stroke", "result"))
    assert str(hitter.accuracy) == "1/2 (50%)"  # 11.0 was the Guest's per the tracker
    assert str(stroke.accuracy) == "1/2 (50%)"
    assert hitter.confusion == {"guest->host": 1, "host->host": 1}
    assert report.rejected == {"none": 0, "bounce": 1, "other": 0}
    assert "hit/bounce confusions" in "\n".join(report.lines())


def test_abstentions_are_counted_apart_from_wrong_answers(labelled):
    _, tracker, data = labelled
    window = {
        "id": "r9999",
        "kind": "rally",
        "start": 24.0,
        "end": 26.1,
        "point_number": 3,
        "stratum": {},
    }
    data["samples"].append(window)
    events = [
        {"kind": "hit", "pts": 25.0, "hitter": "host", "stroke": "Serve", "result": "in"},
        {"kind": "hit", "pts": 26.0, "hitter": "guest", "stroke": "Backhand", "result": "net"},
    ]
    benchmark.set_window_labels(
        data, tracker, "r9999", events=events, point=None, complete=True, by="me"
    )
    report = benchmark_eval.score(data, tracker)
    stroke = report.attributes["stroke"]
    assert (stroke.correct, stroke.answered, stroke.abstained) == (1, 1, 1)  # "Unclear" abstains
    assert str(stroke.abstain_rate) == "1/2 (50%)"


def test_without_checkpoints_bounces_and_nets_are_not_claimed(labelled):
    _, tracker, data = labelled
    tracker.bounces = tracker.nets = None
    rally = _sample(data, "rally")
    benchmark.set_window_labels(
        data,
        tracker,
        rally["id"],
        events=[{"kind": "bounce", "pts": 10.5}],
        point=None,
        complete=True,
        by="me",
    )
    report = benchmark_eval.score(data, tracker)
    assert report.events["bounce"].available is False
    assert "could not be read" in "\n".join(report.lines())


def test_corrections_are_scored_apart_as_biased(labelled):
    record, tracker, data = labelled
    corrections.correct_shots(
        record,
        1,
        [
            {"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand", "player": HOST}},
            {"op": "delete", "shot": "p1s3"},
        ],
        by="me",
        now=lambda: STAMP,
    )
    corrections.correct_shots(
        record,
        3,
        [{"op": "edit", "shot": "p3s2", "values": {"player": GUEST}}],
        by="me",
        now=lambda: STAMP,
    )
    benchmark.merge_correction_labels(data, record)
    report = benchmark_eval.score(data, tracker)
    fixed = report.correction_attributes
    assert str(fixed["stroke"].accuracy) == "0/1 (0%)"
    assert str(fixed["hitter"].accuracy) == "1/2 (50%)"
    assert report.rejected["none"] == 1
    assert report.attributes["stroke"].answered == 0  # never mixed into the sampled numbers
    assert any("biased low" in note for note in report.notes)
    assert "reviewer corrected" in "\n".join(report.lines())


def test_points_are_scored_with_boundaries_and_winners(labelled):
    _, tracker, data = labelled
    rally = _sample(data, "rally")
    benchmark.set_window_labels(
        data,
        tracker,
        rally["id"],
        events=[],
        point={
            "real": True,
            "start": 10.1,
            "end": 13.3,
            "server": "host",
            "side": "deuce",
            "host_won": True,
            "attempts": 1,
        },
        complete=False,
        by="me",
    )
    gap = next(s for s in data["samples"] if s["kind"] == "gap" and s["start"] > 30)
    benchmark.set_window_labels(
        data, tracker, gap["id"], events=[], point={"real": False}, complete=True, by="me"
    )
    data["samples"].append(
        {"id": "g9999", "kind": "gap", "start": 70.0, "end": 76.0, "stratum": {}}
    )
    benchmark.set_window_labels(
        data,
        tracker,
        "g9999",
        events=[],
        point={"real": True, "start": 71.0, "end": 75.0, "uncertain": True},
        complete=True,
        by="me",
    )
    report = benchmark_eval.score(data, tracker)
    points = report.points
    assert points["points_found"] == {"hits": 1, "total": 1, "value": 1.0}
    assert points["non_points_clean"]["total"] == 1
    assert points["server"]["hits"] == 1 and points["host_won"]["hits"] == 1
    assert report.boundaries["start"].median == pytest.approx(0.1)
    assert report.boundaries["end"].median == pytest.approx(0.3)
    assert report.set_aside["points"] == 1
    text = "\n".join(report.lines())
    assert "start error s" in text and "winner (called)" in text
