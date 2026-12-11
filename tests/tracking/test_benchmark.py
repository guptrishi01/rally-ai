"""Tests for the human-labelled benchmark: sampling, prefill, the label file, splits."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swingvision_import import corrections
from tests.swingvision_import.tracked_match import GUEST, HOST, tracked_record
from tests.tracking.benchmark_helpers import ball_track, config, view
from tracking import benchmark, dataset

STAMP = "2026-11-27T10:00:00+00:00"


def _file(tmp_path, record=None, tracker=None, **kwargs):
    record = record or tracked_record()
    tracker = tracker or view(record)
    settings = config(tmp_path, **kwargs)
    samples = benchmark.sample_match(tracker, settings)
    data = benchmark.new_label_file(
        record, tracker, samples, split="test", config=settings, created=STAMP
    )
    return record, tracker, settings, data


def _first(data, kind):
    return next(s for s in data["samples"] if s["kind"] == kind)


# -- where labels live ------------------------------------------------------


def test_labels_live_outside_the_repository(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert benchmark.default_labels_dir() == tmp_path / "rally-ai" / "benchmark"
    monkeypatch.delenv("LOCALAPPDATA")
    assert benchmark.default_labels_dir().parts[-2:] == ("rally-ai", "benchmark")
    repo = Path(__file__).resolve().parents[2]
    assert repo not in benchmark.default_labels_dir().parents


# -- the tracker's ball -----------------------------------------------------


def test_the_ball_lookup_finds_frames_by_number_and_by_time():
    lookup = benchmark.BallLookup.from_track(ball_track())
    assert lookup.at(frame=505) == {
        "frame": 505,
        "pts": 10.1,
        "state": "measured",
        "x": 900.0,
        "y": 400.0,
        "confidence": 0.9,
    }
    assert lookup.at(pts=10.101)["frame"] == 505
    assert lookup.at(pts=10.109)["frame"] == 505  # nearest within 25 ms
    assert lookup.at(frame=99999) is None
    assert lookup.at(pts=999.0) is None
    assert lookup.at() is None
    assert lookup.at(frame=10)["state"] == "none"
    assert lookup.at(frame=10)["x"] is None
    assert lookup.at(pts=13.48)["state"] == "bridged"
    empty = benchmark.BallLookup(*(np.array([]) for _ in range(4)), np.zeros((0, 2)))
    assert empty.index_of(frame=1) is None


def test_the_view_knows_names_ends_and_frames():
    tracker = view()
    assert (tracker.side_of(HOST), tracker.side_of(GUEST), tracker.side_of("x")) == (
        "host",
        "guest",
        None,
    )
    assert tracker.name_of("guest") == GUEST
    assert tracker.name_of(None) is None
    # The net line is at y = 1000 - 40 * 11.885 = 524.6 pixels.
    assert tracker.image_end(900, 400) == "far"
    assert tracker.image_end(900, 800) == "near"
    assert tracker.image_end(None, 800) is None
    assert tracker.frame_of(10.1) == 505
    assert tracker.frame_of(999.0) is None
    tracker.ball = None
    assert tracker.frame_of(10.1) is None
    tracker.homography = None
    assert tracker.image_end(900, 400) is None


def test_a_vertical_net_line_still_splits_the_picture():
    tracker = view()
    tracker.homography = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert tracker.image_end(11.885, 0.0) in ("far", "near")


def test_only_a_tracked_match_can_be_benchmarked():
    record = tracked_record()
    record.tracking = None
    with pytest.raises(benchmark.LabelFileError):
        benchmark.tracker_view(record)


def test_the_view_reads_the_checkpoints_owning_each_event(monkeypatch, tmp_path):
    for k in range(3):
        (tmp_path / f"chunk_{k:04d}.pkl").write_bytes(b"")
    full = ball_track()
    halves = [
        benchmark.BallLookup.from_track(full),  # unused: just checks from_track is order-safe
    ]
    assert halves

    def chunk(index, start, end, last=False):
        keep = (full.frame_pts >= start) & (full.frame_pts < end)
        part = type(full)(
            full.frame_numbers[keep],
            full.frame_pts[keep],
            full.state[keep],
            full.confidence[keep],
            full.image_xy[keep],
            full.segment[keep],
            full.image_size,
            full.source,
        )
        bounce = SimpleNamespace(pts=end - 0.5, image_xy=(1, 2), half="far", confidence=0.5)
        spill = SimpleNamespace(pts=end + 1.0, image_xy=(1, 2), half="far", confidence=0.5)
        net = SimpleNamespace(pts=end - 0.2, image_xy=(3, 4), confidence=0.4)
        return SimpleNamespace(
            window=SimpleNamespace(start=start, end=end, last=last),
            ball=part,
            bounces=[bounce, spill],
            nets=[net],
        )

    chunks = {0: chunk(0, 0.0, 30.0), 1: None, 2: chunk(2, 30.0, 60.0, last=True)}

    class FakeStore:
        def __init__(self, folder):
            self.folder = folder

        def load_chunk(self, index):
            return chunks[index]

    import tracking.pipeline

    monkeypatch.setattr(tracking.pipeline, "CheckpointStore", FakeStore)
    ball, bounces, nets = benchmark.load_checkpoint_events(tmp_path)
    assert len(ball.frame_numbers) == len(full.frame_numbers)
    assert [b["pts"] for b in bounces] == [29.5, 59.5]  # each kept once, by its owner
    assert [n["pts"] for n in nets] == [29.8, 59.8]

    record = tracked_record()
    record.tracking["run"] = {"work_folder": str(tmp_path)}
    assert benchmark.tracker_view(record).ball is not None
    chunks.update({0: None, 2: None})
    assert benchmark.load_checkpoint_events(tmp_path) == (None, [], [])


# -- sampling ---------------------------------------------------------------


def test_stratified_sampling_shares_places_and_spreads_over_time():
    items = [("a", t) for t in range(10)] + [("b", t) for t in range(100, 102)]
    picked = benchmark.stratified(items, 6, random.Random(1), lambda i: i[0], lambda i: i[1])
    assert len(picked) == 6
    assert sum(1 for i in picked if i[0] == "b") == 2  # the small stratum gives its spare places
    assert picked == sorted(picked, key=lambda i: i[1])
    weighted = benchmark.stratified(
        items, 3, random.Random(1), lambda i: i[0], lambda i: i[1], weight=lambda k: 2
    )
    assert len(weighted) == 3
    assert benchmark.stratified([], 3, random.Random(1), str, str) == []
    assert benchmark._spread(items, 0, random.Random(1), lambda i: i[1]) == []
    assert (
        len(benchmark.stratified(items, 50, random.Random(1), lambda i: i[0], lambda i: i[1])) == 12
    )


def test_a_match_is_sampled_by_strata_and_reproducibly(tmp_path):
    record, tracker, settings, data = _file(tmp_path)
    samples = data["samples"]
    kinds = [s["kind"] for s in samples]
    assert kinds.count("rally") == 2  # only two tracked points exist
    assert kinds.count("ball_frame") == 12
    assert kinds.count("gap") == 3
    rally = _first(data, "rally")
    assert rally["stratum"] == {"end": "near", "phase": "rally", "tracker": "called"}
    assert rally["start"] == 9.0 and rally["end"] == 14.5
    gaps = [s for s in samples if s["kind"] == "gap"]
    assert {g["stratum"]["why"] for g in gaps} == {"no_tracked_point", "tracker_excluded"}
    assert any(g.get("point_number") == 9 for g in gaps)
    ends = [s["stratum"]["end"] for s in samples if s["kind"] == "ball_frame"]
    assert ends.count("far") >= ends.count("near")  # the far end is weighted up
    assert benchmark.sample_match(tracker, settings) == samples
    assert data["sampling"]["strata"]["rally"]


def test_without_a_ball_track_frames_are_sampled_by_frame_rate(tmp_path):
    tracker = view(with_ball=False)
    samples = benchmark.sample_match(tracker, config(tmp_path))
    frames = [s for s in samples if s["kind"] == "ball_frame"]
    assert frames and all(s["frame"] is None for s in frames)
    assert {s["stratum"]["tracker"] for s in frames} == {"none"}


def test_points_with_unsure_winners_form_their_own_stratum(tmp_path):
    record = tracked_record(calls="suggestion")
    _, _, _, data = _file(tmp_path, record=record, tracker=view(record))
    assert {s["stratum"]["tracker"] for s in data["samples"] if s["kind"] == "rally"} == {
        "not_called"
    }


# -- prefill ----------------------------------------------------------------


def test_the_prefill_is_what_the_tracker_said(tmp_path):
    record, tracker, _, data = _file(tmp_path)
    ball = next(s for s in data["samples"] if s["kind"] == "ball_frame" and s["frame"])
    assert benchmark.prefill(tracker, ball)["ball"]["frame"] == ball["frame"]
    rally = _first(data, "rally")
    filled = benchmark.prefill(tracker, rally)
    assert [e["kind"] for e in filled["events"]] == ["hit", "bounce", "hit", "bounce", "hit", "hit"]
    first = filled["events"][0]
    assert first == {
        "kind": "hit",
        "pts": 10.0,
        "hitter": "host",
        "stroke": "Serve",
        "result": "in",
        "tracker_ref": "p1s1",
    }
    assert filled["point"]["server"] == "host"
    assert filled["point"]["side"] == "deuce"
    assert filled["point"]["host_won"] is True
    second = {"kind": "rally", "start": 19.0, "end": 27.5, "point_number": 3}
    events = benchmark.prefill(tracker, second)["events"]
    last_hit = [e for e in events if e["kind"] == "hit"][-1]
    assert last_hit["stroke"] is None  # the tracker's "Unclear" is no answer
    assert last_hit["result"] == "net"
    assert [e["kind"] for e in events].count("net") == 1
    assert benchmark.prefill(tracker, second)["point"]["attempts"] == 2
    tracker.ball = None
    assert benchmark.prefill(tracker, ball) == {"ball": None}


def test_a_rally_window_falls_back_to_the_point_inside_it(tmp_path):
    tracker = view()
    filled = benchmark.prefill(tracker, {"kind": "rally", "start": 9, "end": 14, "point_number": 5})
    assert filled["point"]["start"] == 10.0
    gap = benchmark.prefill(tracker, {"kind": "gap", "start": 40, "end": 46, "point_number": None})
    assert gap["point"] is None
    assert [e["kind"] for e in gap["events"]] == ["bounce"]
    empty = benchmark.prefill(tracker, {"kind": "rally", "start": 70, "end": 75})
    assert empty == {"events": [], "point": None}


# -- the label file ----------------------------------------------------------


def test_a_new_label_file_names_its_match_and_split(tmp_path):
    record, _, settings, data = _file(tmp_path)
    assert data["format"] == benchmark.LABEL_FORMAT
    assert data["version"] == benchmark.LABEL_VERSION
    assert data["match"]["key"] == "m"
    assert data["match"]["video"]["sha256"] == "abc123"
    assert data["sampling"]["config"]["labels_dir"] is None
    assert benchmark.label_path(settings, record).name == "m.labels.json"
    record.pending_name = None
    assert benchmark.match_key(record) == "2026-08-21_Guest"
    with pytest.raises(benchmark.LabelFileError, match="split"):
        benchmark.new_label_file(record, view(record), [], split="dev", config=settings)


def test_label_files_round_trip_atomically(tmp_path):
    record, tracker, settings, data = _file(tmp_path)
    path = benchmark.save_labels(benchmark.label_path(settings, record), data)
    assert benchmark.load_labels(path) == data
    assert not path.with_suffix(".json.tmp").exists()
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="JSON"):
        benchmark.load_labels(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(format="other"), "not a Rally AI"),
        (lambda d: d.update(version=99), "version 99"),
        (lambda d: d.update(split="dev"), "split"),
        (lambda d: d.update(points=None), "points"),
        (lambda d: d["ball"].append({"source": "magic", "by": "x"}), "source"),
        (lambda d: d["ball"].append({"source": "labeller"}), "who"),
        (lambda d: d["ball"].append({"source": "labeller", "by": "x", "pts": "a"}), "number"),
        (
            lambda d: d["ball"].append({"source": "labeller", "by": "x", "pts": float("inf")}),
            "finite",
        ),
        (
            lambda d: d["ball"].append(
                {"source": "labeller", "by": "x", "pts": 1, "visibility": "maybe"}
            ),
            "visibility",
        ),
        (
            lambda d: d["ball"].append(
                {"source": "labeller", "by": "x", "pts": 1, "visibility": "visible"}
            ),
            "x",
        ),
        (lambda d: d["events"].append({"source": "labeller", "by": "x", "pts": 1}), "kind"),
        (
            lambda d: d["events"].append(
                {"source": "labeller", "by": "x", "pts": 1, "kind": "hit", "real": False}
            ),
            "really",
        ),
        (
            lambda d: d["events"].append(
                {"source": "labeller", "by": "x", "pts": 1, "kind": "hit", "hitter": "umpire"}
            ),
            "hitter",
        ),
        (
            lambda d: d["events"].append(
                {"source": "labeller", "by": "x", "pts": 1, "kind": "hit", "stroke": "Lob"}
            ),
            "stroke",
        ),
        (lambda d: d.update(blind="yes"), "blind must be true or false"),
        (
            lambda d: d["events"].append(
                {"source": "labeller", "by": "x", "pts": 1, "kind": "hit", "result": "wide"}
            ),
            "result",
        ),
        (
            lambda d: d["events"].append(
                {"source": "labeller", "by": "x", "pts": 1, "kind": "hit", "end": "middle"}
            ),
            "end must be",
        ),
        (
            lambda d: d["ball"].append(
                {
                    "source": "labeller",
                    "by": "x",
                    "pts": 1,
                    "visibility": "not_visible",
                    "visibility_tier": "behind",
                }
            ),
            "visibility_tier must be",
        ),
        (
            lambda d: d["ball"].append(
                {
                    "source": "labeller",
                    "by": "x",
                    "pts": 1,
                    "visibility": "not_visible",
                    "visibility_tier": "partly_hidden",
                }
            ),
            "needs visibility",
        ),
        (
            lambda d: d["points"].append({"source": "labeller", "by": "x", "start": 5, "end": 4}),
            "ends before",
        ),
        (
            lambda d: d["points"].append(
                {"source": "labeller", "by": "x", "real": False, "server": "ball boy"}
            ),
            "server",
        ),
        (
            lambda d: d["points"].append(
                {"source": "labeller", "by": "x", "real": False, "side": "middle"}
            ),
            "side",
        ),
        (
            lambda d: d["points"].append(
                {"source": "labeller", "by": "x", "real": False, "host_won": "yes"}
            ),
            "host_won",
        ),
    ],
)
def test_a_malformed_label_file_is_refused(tmp_path, change, message):
    _, _, _, data = _file(tmp_path)
    change(data)
    with pytest.raises(benchmark.LabelFileError, match=message):
        benchmark.validate(data)


def test_a_ball_label_records_whether_it_changed_the_prefill(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    seen = next(
        s
        for s in data["samples"]
        if s["kind"] == "ball_frame" and s["stratum"]["tracker"] != "none"
    )
    before = benchmark.prefill(tracker, seen)["ball"]
    label = benchmark.set_ball_label(
        data,
        tracker,
        seen["id"],
        visibility="visible",
        x=before["x"] + 1,
        y=before["y"],
        by="me",
        at=STAMP,
    )
    assert label["changed"] is False  # within 3 px: a confirmation
    assert label["end"] in ("near", "far")
    assert label["frame"] == seen["frame"]
    label = benchmark.set_ball_label(
        data,
        tracker,
        seen["id"],
        visibility="visible",
        x=before["x"] + 40,
        y=before["y"],
        by="me",
        pts=seen["pts"],
        frame=seen["frame"],
        uncertain=True,
    )
    assert label["changed"] is True
    assert label["uncertain"] is True
    assert len(data["ball"]) == 1  # replaced, not added
    label = benchmark.set_ball_label(data, tracker, seen["id"], visibility="not_visible", by="me")
    assert (label["changed"], label["x"], label["end"]) == (True, None, None)
    unseen = next(
        s
        for s in data["samples"]
        if s["kind"] == "ball_frame" and s["stratum"]["tracker"] == "none"
    )
    assert (
        benchmark.set_ball_label(data, tracker, unseen["id"], visibility="not_visible", by="me")[
            "changed"
        ]
        is False
    )
    assert (
        benchmark.set_ball_label(
            data, tracker, unseen["id"], visibility="visible", x=5, y=5, by="me"
        )["changed"]
        is True
    )
    with pytest.raises(benchmark.LabelFileError, match="No sample"):
        benchmark.set_ball_label(data, tracker, "b9999", visibility="not_visible", by="me")
    with pytest.raises(benchmark.LabelFileError, match="not"):
        benchmark.set_ball_label(data, tracker, "r0001", visibility="not_visible", by="me")
    with pytest.raises(benchmark.LabelFileError, match="visibility"):
        benchmark.set_ball_label(data, tracker, seen["id"], visibility="half", by="me")


def test_a_window_is_labelled_as_confirmations_adjustments_and_rejections(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    rally = _first(data, "rally")
    events = [
        {
            "kind": "hit",
            "pts": 10.0,
            "hitter": "host",
            "stroke": "Serve",
            "result": "in",
            "tracker_ref": "p1s1",
        },
        {"kind": "bounce", "pts": 10.5, "result": "in", "prefill_index": 1},
        {
            "kind": "hit",
            "pts": 11.2,
            "hitter": "guest",
            "stroke": "Forehand",
            "result": "in",
            "tracker_ref": "p1s2",
        },
        {"kind": "hit", "pts": 11.6, "real": False, "really": "bounce", "tracker_ref": "p1s3"},
        {"kind": "hit", "pts": 12.5, "hitter": "host", "stroke": "Backhand", "result": "in"},
        {
            "kind": "hit",
            "pts": 13.0,
            "hitter": "guest",
            "stroke": "Backhand",
            "result": "out",
            "tracker_ref": "p1s4",
            "uncertain": True,
        },
        {"kind": "net", "pts": 13.4},
    ]
    point = {
        "real": True,
        "start": 10.0,
        "end": 13.0,
        "server": "host",
        "side": "deuce",
        "host_won": True,
        "attempts": 1,
    }
    saved = benchmark.set_window_labels(
        data, tracker, rally["id"], events=events, point=point, complete=True, by="me", at=STAMP
    )
    changed = [e["changed"] for e in saved["events"]]
    # confirmed serve, confirmed bounce, moved 0.2 s, rejected, added, stroke changed, added
    assert changed == [False, False, True, True, True, True, True]
    assert saved["events"][3]["really"] == "bounce"
    assert saved["events"][4]["prefill"] is None
    assert saved["point"]["changed"] is False
    assert saved["window"]["complete"] is True
    moved = {**point, "end": 13.4}
    saved = benchmark.set_window_labels(
        data, tracker, rally["id"], events=events[:1], point=moved, complete=False, by="me"
    )
    assert saved["point"]["changed"] is True
    assert len(data["events"]) == 1 and len(data["windows"]) == 1  # replaced
    assert "end" not in saved["events"][0]  # the court end is optional
    saved = benchmark.set_window_labels(
        data,
        tracker,
        rally["id"],
        events=[{**events[0], "end": "far"}],
        point=moved,
        complete=False,
        by="me",
    )
    assert saved["events"][0]["end"] == "far"
    saved = benchmark.set_window_labels(
        data, tracker, rally["id"], events=[], point=None, complete=True, by="me"
    )
    assert data["points"] == [] and saved["point"] is None
    gap = _first(data, "gap")
    saved = benchmark.set_window_labels(
        data, tracker, gap["id"], events=[], point={"real": False}, complete=True, by="me"
    )
    assert saved["point"]["changed"] is True  # the tracker had no point there to agree with
    with pytest.raises(benchmark.LabelFileError, match="prefill_index"):
        benchmark.set_window_labels(
            data,
            tracker,
            rally["id"],
            events=[{"kind": "hit", "pts": 1, "prefill_index": 99}],
            point=None,
            complete=True,
            by="me",
        )
    with pytest.raises(benchmark.LabelFileError):
        benchmark.set_window_labels(
            data,
            tracker,
            _first(data, "ball_frame")["id"],
            events=[],
            point=None,
            complete=True,
            by="me",
        )


def test_an_event_changed_test_covers_kind_and_attributes():
    before = {"kind": "hit", "pts": 1.0, "hitter": "host", "stroke": "Serve"}
    same = {"kind": "hit", "pts": 1.0, "hitter": "host", "stroke": None}
    assert benchmark._event_changed(same, before, 0.03) is False
    assert benchmark._event_changed({**same, "kind": "bounce"}, before, 0.03) is True
    assert benchmark._event_changed({**same, "hitter": "guest"}, before, 0.03) is True


def test_progress_counts_samples_labels_and_changes(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    ball = _first(data, "ball_frame")
    benchmark.set_ball_label(data, tracker, ball["id"], visibility="visible", x=1, y=1, by="me")
    done = benchmark.progress(data)
    assert done["ball_frame"] == {"samples": 12, "labelled": 1}
    assert done["rally"] == {"samples": 2, "labelled": 0}
    assert done["labels"] == 1
    assert done["from_corrections"] == 0


# -- corrections become labels -----------------------------------------------


def test_review_corrections_become_event_labels(tmp_path):
    record = tracked_record()
    now = lambda: STAMP  # noqa: E731
    corrections.correct_shots(
        record,
        1,
        [
            {"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand", "player": GUEST}},
            {"op": "delete", "shot": "p1s3", "kind": "bounce"},
            {"op": "add", "values": {"video_time": 12.4, "player": HOST, "stroke": "Unclear"}},
        ],
        by="Reviewer",
        now=now,
    )
    corrections.correct_shots(
        record,
        3,
        [
            {"op": "delete", "shot": "p3s2"},
            {"op": "add", "values": {"video_time": 26.0, "player": GUEST}},
        ],
        by="Reviewer",
        now=now,
    )
    corrections.correct_shots(
        record, 3, [{"op": "edit", "shot": "p3s1", "values": {"result": "In"}}], by="R", now=now
    )
    corrections.correct_shots(record, 3, [{"op": "revert", "shot": "p3s1"}], by="R", now=now)
    labels = benchmark.labels_from_corrections(record)
    by_ref = {label["correction"]["shot"]: label for label in labels}
    assert set(by_ref) == {
        "p1s2",
        "p1s3",
        "p1a1",
        "p3s2",
        "p3a1",
    }  # the reverted shot made no claim
    assert by_ref["p1s2"]["stroke"] == "Backhand"
    assert by_ref["p1s2"]["hitter"] == "guest"
    assert by_ref["p1s2"]["prefill"]["stroke"] == "Forehand"
    assert by_ref["p1s3"]["real"] is False and by_ref["p1s3"]["really"] == "bounce"
    assert by_ref["p3s2"]["really"] == "none"
    assert by_ref["p1a1"]["prefill"] is None and by_ref["p1a1"]["stroke"] is None
    assert all(label["source"] == "correction" for label in labels)
    assert all(label["sample"] is None for label in labels)

    _, tracker, _, data = _file(tmp_path, record=record)
    assert benchmark.merge_correction_labels(data, record) == 5
    assert benchmark.merge_correction_labels(data, record) == 5  # replaced, never duplicated
    assert benchmark.progress(data)["from_corrections"] == 5
    benchmark.validate(data)
    assert benchmark.merge_correction_labels(data, tracked_record()) == 0
    assert benchmark.labels_from_corrections(SimpleNamespace(tracking=None)) == []


# -- splits ------------------------------------------------------------------


def test_a_match_keeps_its_split_for_good(tmp_path):
    settings = config(tmp_path)
    record = tracked_record()
    assert benchmark.read_manifest(settings)["matches"] == {}
    assert benchmark.assign_split(settings, record) == "test"
    assert benchmark.assign_split(settings, record) == "test"
    assert benchmark.assign_split(settings, record, "test") == "test"
    with pytest.raises(benchmark.LabelFileError, match="never moves"):
        benchmark.assign_split(settings, record, "train")
    manifest = json.loads(benchmark.manifest_path(settings).read_text(encoding="utf-8"))
    assert manifest["matches"]["abc123"]["label_file"] == "m.labels.json"
    other = tracked_record(pending_name="n.json")
    other.tracking["video"]["checksum"] = None
    assert benchmark.assign_split(settings, other, "train") == "train"
    third = tracked_record(pending_name="o.json")
    third.tracking["video"]["checksum"] = "zzz"
    with pytest.raises(benchmark.LabelFileError, match="split"):
        benchmark.assign_split(settings, third, "dev")
    benchmark.manifest_path(settings).write_text('{"format": "x"}', encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="manifest"):
        benchmark.read_manifest(settings)


def test_a_match_is_found_under_its_checksum_or_its_name(tmp_path):
    settings = config(tmp_path)
    record = tracked_record()  # checksum "abc123", match key "m"
    assert benchmark.lookup_split(settings, record) is None
    with pytest.raises(benchmark.LabelFileError, match="No split manifest"):
        benchmark.check_export_split(settings, record, "train")  # fails closed
    benchmark.register_video(settings, "f" * 64, "test", "match two")
    # The record has a checksum of its own, but the caller hashed the file too.
    assert benchmark.lookup_split(settings, record, checksum="f" * 64)[1]["split"] == "test"
    with pytest.raises(benchmark.LabelFileError, match="never moves"):
        benchmark.assign_split(settings, record, "train", checksum="f" * 64)
    assert benchmark.split_keys(record, "f" * 64) == ["abc123", "f" * 64, "m"]
    assert benchmark.split_keys(record, "abc123") == ["abc123", "m"]


def test_a_test_match_recorded_by_name_is_not_recorded_again_as_train(tmp_path):
    settings = config(tmp_path)
    unhashed = tracked_record()
    unhashed.tracking["video"]["checksum"] = None
    assert benchmark.assign_split(settings, unhashed, "test") == "test"  # keyed "m"
    hashed = tracked_record()  # the same match, now with its checksum
    with pytest.raises(benchmark.LabelFileError, match="never moves"):
        benchmark.assign_split(settings, hashed, "train")
    with pytest.raises(benchmark.LabelFileError, match="test split.*leaks the test set"):
        benchmark.check_export_split(settings, hashed, "val")
    # Even as the test set it is exported only once identified by SHA-256.
    with pytest.raises(benchmark.LabelFileError, match="no SHA-256"):
        benchmark.check_export_split(settings, hashed, "test")
    assert list(benchmark.read_manifest(settings)["matches"]) == ["m"]


def test_a_train_match_is_exported_only_as_train(tmp_path):
    settings = config(tmp_path)
    record = tracked_record()
    record.tracking["video"]["checksum"] = "c" * 64
    benchmark.assign_split(settings, record, "train")
    assert benchmark.check_export_split(settings, record, "train") == "train"
    with pytest.raises(benchmark.LabelFileError, match="never moves"):
        benchmark.check_export_split(settings, record, "test")
    with pytest.raises(benchmark.LabelFileError, match="split must be one of"):
        benchmark.check_export_split(settings, record, "dev")


def test_a_match_recorded_in_two_splits_fails_closed(tmp_path):
    settings = config(tmp_path)
    record = tracked_record()
    benchmark.register_video(settings, "f" * 64, "train", "x")
    manifest = benchmark.read_manifest(settings)
    manifest["matches"]["m"] = {"split": "test", "match": "m"}
    benchmark.manifest_path(settings).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="more than one split"):
        benchmark.lookup_split(settings, record, checksum="f" * 64)
    with pytest.raises(benchmark.LabelFileError, match="more than one split"):
        benchmark.assign_split(settings, record, "test", checksum="f" * 64)


def test_registering_a_recording_by_checksum(tmp_path):
    settings = config(tmp_path)
    sha = "0123456789abcdef" * 4
    entry, written = benchmark.register_video(
        settings, sha, "test", " m2 ", video_name="v.mp4", registered_on="2026-12-02", dry_run=True
    )
    assert (entry["split"], entry["match"], written) == ("test", "m2", False)
    assert not benchmark.manifest_path(settings).exists()
    entry, written = benchmark.register_video(settings, sha, "test", "m2")
    assert written and entry["registered"]["by"] == "register_split"
    assert benchmark.register_video(settings, sha, "test", "again") == (entry, False)
    with pytest.raises(benchmark.LabelFileError, match="already in the test split"):
        benchmark.register_video(settings, sha, "val", "m2")
    with pytest.raises(benchmark.LabelFileError, match="SHA-256"):
        benchmark.register_video(settings, sha.upper(), "test", "m2")
    with pytest.raises(benchmark.LabelFileError, match="split"):
        benchmark.register_video(settings, sha, "dev", "m2")
    with pytest.raises(benchmark.LabelFileError, match="name"):
        benchmark.register_video(settings, "1" * 64, "test", "  ")
    assert benchmark.is_sha256(sha) and not benchmark.is_sha256(None)


# -- feeding other consumers -------------------------------------------------


def test_point_labels_read_as_footage_labels(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    benchmark.set_window_labels(
        data,
        tracker,
        _first(data, "rally")["id"],
        events=[],
        point={"real": True, "start": 10, "end": 13, "server": "host", "uncertain": True},
        complete=False,
        by="me",
    )
    gap = _first(data, "gap")
    benchmark.set_window_labels(
        data, tracker, gap["id"], events=[], point={"real": False}, complete=True, by="me"
    )
    points = benchmark.to_footage_labels(data)["points"]
    assert points[0]["uncertain"] is True and points[0]["server"] == "host"
    assert points[1] == {
        "start": gap["start"],
        "end": gap["end"],
        "real": False,
        "server": None,
        "host_won": None,
        "side": None,
        "attempts": None,
        "uncertain": False,
        "note": None,
    }


def test_human_ball_labels_become_training_rows_that_outrank_the_tracker(tmp_path):
    record, tracker, _, data = _file(tmp_path)
    frames = [s for s in data["samples"] if s["kind"] == "ball_frame"]
    benchmark.set_ball_label(
        data, tracker, frames[0]["id"], visibility="visible", x=10, y=20, by="me"
    )
    benchmark.set_ball_label(data, tracker, frames[1]["id"], visibility="not_visible", by="me")
    benchmark.set_ball_label(
        data, tracker, frames[2]["id"], visibility="visible", x=1, y=1, by="me", uncertain=True
    )
    with pytest.raises(benchmark.LabelFileError, match="test set"):
        benchmark.ball_training_rows(data, record, split="train")
    rows = benchmark.ball_training_rows(data, record, split="test")
    assert len(rows) == 2  # the uncertain one is not trained on
    seen, unseen = sorted(rows, key=lambda r: r.visibility, reverse=True)
    assert (seen.label_source, seen.visibility, seen.x, seen.y) == (dataset.HUMAN, 1, 10, 20)
    assert (unseen.visibility, unseen.x) == (0, None)
    assert seen.clip.startswith("p")
    data["split"] = "train"
    data["ball"][0]["pts"] = 55.0
    rows = benchmark.ball_training_rows(data, record, split="train")
    assert any(row.clip.startswith("h") and row.point_number == -1 for row in rows)
    data["ball"][0]["frame"] = None
    with pytest.raises(benchmark.LabelFileError, match="frame number"):
        benchmark.ball_training_rows(data, record, split="train")


def test_ball_labels_export_as_tracknet_csv(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    frames = [s for s in data["samples"] if s["kind"] == "ball_frame"]
    benchmark.set_ball_label(
        data, tracker, frames[1]["id"], visibility="visible", x=10.5, y=20, by="me"
    )
    benchmark.set_ball_label(data, tracker, frames[0]["id"], visibility="not_visible", by="me")
    benchmark.set_ball_label(
        data, tracker, frames[2]["id"], visibility="visible", x=1, y=1, by="me", uncertain=True
    )
    lines = benchmark.tracknet_csv(data).splitlines()
    assert lines[0] == "Frame,Visibility,X,Y"
    assert lines[1:] == [f"{frames[0]['frame']},0,,", f"{frames[1]['frame']},1,10.50,20.00"]
    assert len(benchmark.tracknet_csv(data, include_uncertain=True).splitlines()) == 4


def test_a_hidden_ball_is_never_exported_as_a_no_ball_negative(tmp_path):
    record, tracker, _, data = _file(tmp_path)
    frames = [s for s in data["samples"] if s["kind"] == "ball_frame"]
    for sample, tier in zip(frames, ("hidden", "absent", None)):
        benchmark.set_ball_label(
            data, tracker, sample["id"], visibility="not_visible", visibility_tier=tier, by="me"
        )
    rows = {row.frame: row for row in benchmark.ball_training_rows(data, record, split="test")}
    hidden, absent, untiered = (rows[int(s["frame"])] for s in frames[:3])
    assert (hidden.visibility, hidden.x, hidden.label_source) == (-1, None, dataset.HUMAN)
    assert absent.visibility == 0 and untiered.visibility == 0
    lines = benchmark.tracknet_csv(data).splitlines()
    assert lines[1:] == sorted(
        (f"{s['frame']},0,," for s in frames[1:3]), key=lambda line: int(line.split(",")[0])
    )
    assert not any(line.startswith(f"{frames[0]['frame']},") for line in lines)
    assert benchmark.is_hidden({"visibility": "not_visible", "visibility_tier": "hidden"})
    assert not benchmark.is_hidden({"visibility": "visible", "visibility_tier": "hidden"})
    assert not benchmark.is_hidden({"visibility": "not_visible"})


def test_complete_windows_export_as_bounce_hit_benchmark_sidecars(tmp_path):
    _, tracker, _, data = _file(tmp_path)
    rally = _first(data, "rally")
    events = [
        {"kind": "hit", "pts": 10.0, "hitter": "host", "stroke": "Serve"},
        {"kind": "bounce", "pts": 10.5, "result": "out"},
        {"kind": "hit", "pts": 11.0, "hitter": "guest", "stroke": "Backhand"},
        {"kind": "hit", "pts": 11.6, "real": False, "really": "bounce"},
        {"kind": "net", "pts": 13.4},
        {"kind": "bounce", "pts": 12.3},
    ]
    benchmark.set_window_labels(
        data, tracker, rally["id"], events=events, point=None, complete=True, by="me"
    )
    benchmark.set_window_labels(
        data, tracker, _first(data, "gap")["id"], events=[], point=None, complete=False, by="me"
    )
    [sidecar] = benchmark.to_bounce_hit_gt(data, tracker)
    assert sidecar["fps"] == 50.0
    assert sidecar["frame_offset"] == 450  # 9.0 s at 50 fps
    assert sidecar["events"] == [
        {"frame": 50, "label": "H", "tag": "serve", "player": "near", "stroke": "serve"},
        {"frame": 75, "label": "B", "tag": "out"},
        {"frame": 100, "label": "H", "tag": None, "player": "far", "stroke": "BH"},
        {"frame": 165, "label": "B", "tag": None},
    ]
    assert "1 net contact" in sidecar["notes"]


def test_a_hitters_end_comes_from_their_nearest_tracker_shot():
    tracker = view()
    assert benchmark.end_of(tracker, "guest", 12.0) == "far"
    assert benchmark.end_of(tracker, "guest", 99.0) is None  # nothing within 30 s
    assert benchmark.end_of(tracker, None, 12.0) is None
