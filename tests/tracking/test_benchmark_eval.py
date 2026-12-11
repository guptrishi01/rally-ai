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


def test_a_hidden_ball_is_neither_a_no_ball_frame_nor_a_false_ball(labelled):
    _, tracker, data = labelled
    weak = _sample(data, "ball_frame", tracker="weak")
    none = _sample(data, "ball_frame", tracker="none")
    benchmark.set_ball_label(
        data, tracker, weak["id"], visibility="not_visible", visibility_tier="hidden", by="me"
    )
    benchmark.set_ball_label(
        data, tracker, none["id"], visibility="not_visible", visibility_tier="hidden", by="me"
    )
    ball = benchmark_eval.score(data, tracker).ball
    assert (ball["hidden"], ball["hidden_tracker_ball"], ball["labelled"]) == (2, 1, 2)
    assert ball["false_ball"].total == 0 and ball["false_ball"].hits == 0
    assert ball["detected"].total == 0
    benchmark.set_ball_label(
        data, tracker, weak["id"], visibility="not_visible", visibility_tier="absent", by="me"
    )
    report = benchmark_eval.score(data, tracker)
    assert str(report.ball["false_ball"]) == "1/1 (100%)"
    assert report.ball["hidden"] == 1
    assert "hidden (there, not seen), not scored 1" in "\n".join(report.lines())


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


# Four complete windows, each around tracker events of the synthetic match.
# Tracker: hits 10.0 near, 11.0 far, 12.0 near, 13.0 far, 25.0 near, 26.0
# far; bounces 10.5 far, 11.6 near; a net at 26.2 with no end.
END_WINDOWS = {
    "w1": (
        (9.5, 10.7),
        [
            {"kind": "hit", "pts": 10.02, "hitter": "host"},  # near, found, 20 ms
            {"kind": "bounce", "pts": 10.5, "end": "far"},  # far, found, 0 ms
        ],
    ),
    "w2": (
        (10.8, 11.8),
        [
            {"kind": "hit", "pts": 11.04, "hitter": "guest"},  # far, found, 40 ms
            {"kind": "hit", "pts": 11.3, "hitter": "guest"},  # far, missed
        ],  # the tracker's near bounce at 11.6 is a false bounce
    ),
    "w3": (
        (11.9, 13.2),
        [
            {"kind": "hit", "pts": 12.06, "hitter": "host"},  # near, found, 60 ms
            {"kind": "hit", "pts": 13.0, "hitter": "guest", "uncertain": True},  # far, set aside
        ],
    ),
    "w4": (
        (24.5, 26.5),
        [
            {"kind": "hit", "pts": 25.0, "hitter": "host"},  # near, found, 0 ms
            {"kind": "net", "pts": 26.2, "end": "far"},  # far (label's end), found
        ],  # the tracker's far hit at 26.0 is a false hit
    ),
}


def _label_windows(data, tracker, names=tuple(END_WINDOWS)):
    """Adds and labels the named END_WINDOWS as complete windows."""
    for name in names:
        (start, end), events = END_WINDOWS[name]
        data["samples"].append(
            {"id": name, "kind": "rally", "start": start, "end": end, "stratum": {}}
        )
        benchmark.set_window_labels(
            data, tracker, name, events=events, point=None, complete=True, by="me"
        )


def _counts(entry):
    score = entry.score
    return score.true_positives, score.false_positives, score.false_negatives


def test_events_are_split_by_court_end_with_exact_counts_and_timing(labelled):
    _, tracker, data = labelled
    _label_windows(data, tracker)
    report = benchmark_eval.score(data, tracker)
    by_end = report.events_by_end
    hit_near, hit_far = by_end["hit"]["near"], by_end["hit"]["far"]
    assert _counts(hit_near) == (3, 0, 0)
    assert hit_near.score.timing_ms.median == 20.0
    assert hit_near.score.timing_ms.p90 == 52.0  # 90th percentile of 0, 20 and 60 ms
    assert _counts(hit_far) == (1, 1, 1)
    assert (hit_far.score.timing_ms.median, hit_far.score.timing_ms.p90) == (40.0, 40.0)
    assert set(by_end["hit"]) == {"near", "far"}
    assert _counts(by_end["bounce"]["far"]) == (1, 0, 0)
    assert _counts(by_end["bounce"]["near"]) == (0, 1, 0)
    assert by_end["bounce"]["near"].score.timing_ms.count == 0
    assert _counts(by_end["net"]["far"]) == (1, 0, 0)
    assert set(by_end["net"]) == {"far"}
    # The per-end counts add up to the overall ones.
    for kind in ("hit", "bounce", "net"):
        overall = report.events[kind]
        totals = [sum(_counts(e)[k] for e in by_end[kind].values()) for k in range(3)]
        assert totals == [overall.true_positives, overall.false_positives, overall.false_negatives]
    assert all(e.windows == 4 for kind in by_end.values() for e in kind.values())


def test_uncertain_labels_are_set_aside_per_end_not_missed(labelled):
    _, tracker, data = labelled
    _label_windows(data, tracker, ("w3",))
    report = benchmark_eval.score(data, tracker)
    far = report.events_by_end["hit"]["far"]
    # The uncertain far hit at 13.0 is neither found nor missed, and the
    # tracker's hit it matched is not a false hit either.
    assert _counts(far) == (0, 0, 0)
    assert far.set_aside == 1
    assert report.set_aside["events"] == 1
    assert far.score.recall.total == 0
    assert "set aside 1" in "\n".join(report.lines())


def test_one_window_gives_no_interval_and_says_why(labelled):
    _, tracker, data = labelled
    _label_windows(data, tracker, ("w1",))
    report = benchmark_eval.score(data, tracker)
    near = report.events_by_end["hit"]["near"]
    assert near.ci95 is None
    assert "no 95% interval for precision has events in 1 of 1 complete window(s)" in near.note
    assert "at least 3 windows" in near.note
    assert near.to_dict()["note"] == near.note
    assert "no 95% interval" in "\n".join(report.lines())
    # The note names the level actually asked for.
    ninety = benchmark_eval.BootstrapConfig(level=0.9)
    assert "no 90% interval" in benchmark_eval.cluster_bootstrap([(1, 0, 0)], ninety)[1]


def test_one_window_with_events_among_empty_ones_claims_no_interval():
    # Resampling one informative window among empty ones would give a
    # zero-width interval; none is claimed and the note says why.
    intervals, note = benchmark_eval.cluster_bootstrap([(5, 1, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)])
    assert intervals is None
    assert "precision has events in 1 of 4 complete window(s)" in note
    assert "recall has events in 1 of 4" in note and "f1 has events in 1 of 4" in note


def test_intervals_are_reproducible_with_a_seed_and_contain_the_estimate(labelled):
    _, tracker, data = labelled
    _label_windows(data, tracker)
    # Two more near-hit windows, one found (the tracker's 20.0) and one
    # missed, so the near recall has a spread to resample.
    extra = {
        "w5": ((19.5, 20.5), [{"kind": "hit", "pts": 20.0, "hitter": "host"}]),
        "w6": ((30.0, 31.0), [{"kind": "hit", "pts": 30.5, "hitter": "host"}]),
    }
    for name, ((start, end), events) in extra.items():
        data["samples"].append(
            {"id": name, "kind": "rally", "start": start, "end": end, "stratum": {}}
        )
        benchmark.set_window_labels(
            data, tracker, name, events=events, point=None, complete=True, by="me"
        )
    settings = benchmark_eval.BootstrapConfig(resamples=500, seed=7)
    first = benchmark_eval.score(data, tracker, bootstrap=settings)
    again = benchmark_eval.score(data, tracker, bootstrap=settings)
    for kind, ends in first.events_by_end.items():
        for end, entry in ends.items():
            assert entry.ci95 == again.events_by_end[kind][end].ci95
            score = entry.score
            estimates = {
                "precision": score.precision.value,
                "recall": score.recall.value,
                "f1": score.f1,
            }
            for name, value in estimates.items():
                interval = (entry.ci95 or {}).get(name)
                if interval is None:  # undefined, or events in too few windows
                    assert value is None or name in entry.note
                    continue
                assert interval["low"] <= value <= interval["high"]
                assert interval["of"] == 500 and interval["complete_windows"] == 6
                assert 3 <= interval["windows"] <= 6
                assert 0 < interval["resamples"] <= 500
    near = first.events_by_end["hit"]["near"]
    assert _counts(near) == (4, 0, 1)
    recall = near.ci95["recall"]
    assert recall["windows"] == 5  # w1, w3, w4, w5 and w6 hold near labels
    assert recall["low"] < 0.8 < recall["high"]  # a real spread, not a single value
    # Far hits: labels only in w2, tracker hits in w2 and w4 - no interval claimed.
    far = first.events_by_end["hit"]["far"]
    assert far.ci95 is None
    assert "precision has events in 2 of 6" in far.note
    assert "recall has events in 1 of 6" in far.note


def test_cluster_bootstrap_resamples_windows_and_reports_undefined_statistics():
    settings = benchmark_eval.BootstrapConfig(resamples=200, seed=1)
    intervals, note = benchmark_eval.cluster_bootstrap([(0, 0, 1)] * 3, settings)
    assert intervals["precision"] is None  # no tracker event in any window
    assert note == (
        "no 95% interval for precision has events in 0 of 3 complete window(s) - it needs "
        "events in at least 3 windows, because windows, not events, are resampled."
    )
    assert intervals["recall"] == {
        "low": 0.0,
        "high": 0.0,
        "level": 0.95,
        "resamples": 200,
        "of": 200,
        "windows": 3,
        "complete_windows": 3,
    }
    # Enough windows hold events, but the one resample drawn (seed 4) missed
    # all of them: nothing is defined, and the note says so.
    lucky = benchmark_eval.BootstrapConfig(resamples=1, seed=4)
    empty = [(0, 0, 0)] * 50
    intervals, note = benchmark_eval.cluster_bootstrap([(1, 1, 1)] * 3 + empty, lucky)
    assert all(v is None for v in intervals.values())
    assert note == "no 95% interval for precision, recall, f1: no resample defined it."
    intervals, note = benchmark_eval.cluster_bootstrap([(0, 0, 1)] * 3 + empty, lucky)
    assert all(v is None for v in intervals.values())
    assert "precision has events in 0 of 53" in note
    assert note.endswith("; no 95% interval for recall, f1: no resample defined it.")
    assert benchmark_eval.cluster_bootstrap([(1, 0, 0)] * 2, settings)[0] is None
    one, _ = benchmark_eval.cluster_bootstrap([(2, 0, 0), (0, 2, 0), (1, 1, 0)], settings)
    two, _ = benchmark_eval.cluster_bootstrap([(2, 0, 0), (0, 2, 0), (1, 1, 0)], settings)
    assert one == two
    assert one["precision"]["low"] <= 0.5 <= one["precision"]["high"]


def test_per_end_scores_carry_every_denominator_in_json_and_text(labelled):
    _, tracker, data = labelled
    _label_windows(data, tracker)
    data["events"].append(
        {
            "sample": "w2",
            "kind": "bounce",
            "pts": 11.4,
            "real": True,
            "uncertain": True,
            "source": "labeller",
            "by": "me",
            "at": STAMP,
        }
    )
    report = benchmark_eval.score(data, tracker)
    plain = json.loads(json.dumps(report.to_dict()))
    far = plain["events_by_end"]["hit"]["far"]
    assert far["precision"] == {"hits": 1, "total": 2, "value": 0.5}
    assert far["recall"] == {"hits": 1, "total": 2, "value": 0.5}
    assert (far["true_positives"], far["false_positives"], far["false_negatives"]) == (1, 1, 1)
    assert far["timing_ms"]["count"] == 1
    assert far["windows"] == 4 and far["set_aside"] == 1
    assert far["ci95"] is None and "precision has events in 2 of 4" in far["note"]
    near = plain["events_by_end"]["hit"]["near"]
    f1 = near["ci95"]["f1"]
    assert (f1["of"], f1["resamples"], f1["windows"], f1["complete_windows"]) == (2000, 1993, 3, 4)
    unknown = plain["events_by_end"]["bounce"]["unknown"]
    assert unknown["set_aside"] == 1 and unknown["true_positives"] == 0
    assert unknown["ci95"] is None and "0 of 4 complete window(s)" in unknown["note"]
    text = "\n".join(report.lines())
    assert "      far      precision 1/2 (50%)  recall 1/2 (50%)" in text
    assert "complete windows 4  set aside 1  (no 95% interval for precision" in text
    assert "precision 3/3 (100%) [95% CI 1.00-1.00; 1993/2000 resamples, 3 windows]" in text


@pytest.mark.parametrize(
    "settings",
    [{"resamples": 0}, {"level": 1.0}, {"level": 0.0}, {"min_windows": 1}],
)
def test_bootstrap_settings_are_checked(settings):
    with pytest.raises(ValueError):
        benchmark_eval.BootstrapConfig(**settings)
