"""Tests for the optional ball visibility tier and the event-timing tolerance mAP."""

from __future__ import annotations

import json

import pytest

from tests.swingvision_import.tracked_match import tracked_record
from tests.tracking.benchmark_helpers import config, view
from tracking import benchmark, benchmark_eval
from tracking.benchmark import LabelFileError

FPS = 60.0


def _label_file(tmp_path):
    record = tracked_record()
    tracker = view(record)
    settings = config(tmp_path)
    data = benchmark.new_label_file(
        record,
        tracker,
        benchmark.sample_match(tracker, settings),
        split="test",
        config=settings,
        created="2026-12-02T00:00:00+00:00",
    )
    return tracker, data


def test_an_older_label_file_without_tiers_still_loads(tmp_path):
    tracker, data = _label_file(tmp_path)
    sample = next(s for s in data["samples"] if s["kind"] == "ball_frame")
    data["ball"].append(
        {  # exactly what version 1 wrote before tiers existed
            "sample": sample["id"],
            "pts": sample["pts"],
            "frame": sample.get("frame"),
            "visibility": "not_visible",
            "x": None,
            "y": None,
            "end": None,
            "uncertain": False,
            "prefill": None,
            "source": "labeller",
            "by": "someone",
            "at": "2026-11-29T00:00:00+00:00",
            "changed": True,
        }
    )
    path = tmp_path / "old.labels.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = benchmark.load_labels(path)
    assert loaded["version"] == benchmark.LABEL_VERSION == 1
    assert "visibility_tier" not in loaded["ball"][0]


def test_a_tier_is_stored_checked_and_must_agree_with_visibility(tmp_path):
    tracker, data = _label_file(tmp_path)
    ball = [s for s in data["samples"] if s["kind"] == "ball_frame"]
    plain = benchmark.set_ball_label(data, tracker, ball[0]["id"], visibility="not_visible", by="t")
    assert plain["visibility_tier"] is None
    partly = benchmark.set_ball_label(
        data,
        tracker,
        ball[1]["id"],
        visibility="visible",
        x=900,
        y=400,
        visibility_tier="partly_hidden",
        by="t",
    )
    assert partly["visibility_tier"] == "partly_hidden"
    hidden = benchmark.set_ball_label(
        data, tracker, ball[2]["id"], visibility="not_visible", visibility_tier="hidden", by="t"
    )
    assert hidden["visibility_tier"] == "hidden"
    benchmark.save_labels(tmp_path / "m.labels.json", data)
    assert benchmark.load_labels(tmp_path / "m.labels.json")["ball"][1]["visibility_tier"] == (
        "partly_hidden"
    )
    with pytest.raises(LabelFileError, match="needs visibility 'visible'"):
        benchmark.set_ball_label(
            data,
            tracker,
            ball[3]["id"],
            visibility="not_visible",
            visibility_tier="visible",
            by="t",
        )
    with pytest.raises(LabelFileError, match="visibility_tier must be one of"):
        benchmark.set_ball_label(
            data, tracker, ball[3]["id"], visibility="not_visible", visibility_tier="foggy", by="t"
        )


def test_an_event_end_is_optional_and_checked(tmp_path):
    tracker, data = _label_file(tmp_path)
    rally = next(s for s in data["samples"] if s["kind"] == "rally")
    saved = benchmark.set_window_labels(
        data,
        tracker,
        rally["id"],
        events=[{"kind": "bounce", "pts": 10.5, "end": "far"}, {"kind": "hit", "pts": 10.0}],
        point=None,
        complete=True,
        by="t",
    )
    assert saved["events"][0]["end"] == "far" and "end" not in saved["events"][1]
    with pytest.raises(LabelFileError, match="end must be"):
        benchmark.set_window_labels(
            data,
            tracker,
            rally["id"],
            events=[{"kind": "bounce", "pts": 10.5, "end": "middle"}],
            point=None,
            complete=True,
            by="t",
        )


def _at(frame):
    return frame / FPS


def test_average_precision_has_known_answers():
    labels = [_at(0), _at(100)]
    perfect = [(_at(0), 0.9), (_at(100), 0.8)]
    assert benchmark_eval.average_precision(labels, perfect, 1, FPS) == 1.0
    # ranked: a hit 1 frame off, a false alarm, a hit 3 frames off
    ranked = [(_at(1), 0.9), (_at(50), 0.8), (_at(103), 0.7)]
    assert benchmark_eval.average_precision(labels, ranked, 2, FPS) == pytest.approx(0.5)
    # precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1 -> interpolated 1 x 0.5 + 2/3 x 0.5
    assert benchmark_eval.average_precision(labels, ranked, 4, FPS) == pytest.approx(5 / 6)
    assert benchmark_eval.average_precision(labels, [], 4, FPS) == 0.0
    assert benchmark_eval.average_precision([], ranked, 4, FPS) is None
    # one prediction can take only one label; the nearest unused one
    double = [(_at(0), 0.9), (_at(1), 0.8)]
    assert benchmark_eval.average_precision([_at(0)], double, 2, FPS) == 1.0
    assert benchmark_eval.average_precision([_at(0), _at(2)], double, 2, FPS) == 1.0


def test_tolerance_map_averages_tolerances_per_class_and_splits_by_end():
    labels = [
        {"kind": "hit", "pts": _at(0), "end": "near"},
        {"kind": "hit", "pts": _at(100), "end": "far"},
        {"kind": "bounce", "pts": _at(200)},
    ]
    predictions = [
        {"kind": "hit", "pts": _at(1), "confidence": 0.9, "end": "near"},
        {"kind": "hit", "pts": _at(50), "confidence": 0.8, "end": "far"},
        {"kind": "hit", "pts": _at(103), "confidence": 0.7},  # no stated end
        {"kind": "bounce", "pts": _at(200)},  # no confidence: ranked as 1.0
    ]
    result = benchmark_eval.tolerance_map(labels, predictions, FPS)
    hit = result["classes"]["hit"]
    assert hit["ap"] == {
        "1": pytest.approx(0.5),
        "2": pytest.approx(0.5),
        "4": pytest.approx(5 / 6),
        "8": pytest.approx(5 / 6),
    }
    assert hit["map"] == pytest.approx((0.5 + 0.5 + 5 / 6 + 5 / 6) / 4)
    assert result["classes"]["bounce"]["map"] == 1.0
    assert result["map"] == pytest.approx((hit["map"] + 1.0) / 2)
    assert result["tolerances_s"] == [round(k / FPS, 4) for k in (1, 2, 4, 8)]
    near, far = hit["by_end"]["near"], hit["by_end"]["far"]
    assert near["labels"] == 1 and near["predictions"] == 2 and near["ap"]["1"] == 1.0
    # far: the far false alarm ranks first, then the unplaced hit 3 frames off
    assert far["ap"]["2"] == 0.0 and far["ap"]["4"] == pytest.approx(0.5)
    assert result["classes"]["bounce"]["by_end"] == {}
    custom = benchmark_eval.tolerance_map(labels, predictions, FPS, tolerances_frames=(4,))
    assert custom["classes"]["hit"]["map"] == pytest.approx(5 / 6)
    nothing = benchmark_eval.tolerance_map([], predictions, FPS)
    assert nothing["map"] is None and nothing["classes"]["hit"]["map"] is None


def test_the_benchmark_report_carries_timing_map_for_complete_windows(tmp_path):
    tracker, data = _label_file(tmp_path)
    assert benchmark_eval.score(data, tracker).timing_map == {}
    rally = next(s for s in data["samples"] if s["kind"] == "rally")  # tracker hits 10, 11, 12, 13
    events = [
        {"kind": "hit", "pts": 10.0, "hitter": "host"},
        {"kind": "hit", "pts": 11.0, "hitter": "host"},
        {"kind": "bounce", "pts": 10.5, "end": "far"},
        {"kind": "hit", "pts": 12.5, "uncertain": True},
    ]
    benchmark.set_window_labels(
        data, tracker, rally["id"], events=events, point=None, complete=True, by="t"
    )
    report = benchmark_eval.score(data, tracker, map_tolerances_frames=(1, 4))
    timing = report.timing_map
    assert timing["tolerances_frames"] == [1, 4]
    assert timing["classes"]["hit"]["labels"] == 2  # the unsure label is left out
    assert timing["classes"]["hit"]["ap"]["1"] is not None
    assert timing["classes"]["bounce"]["labels"] == 1
    assert "far" in timing["classes"]["bounce"]["by_end"]
    text = "\n".join(report.lines())
    assert "tolerance AP 1f" in text
    json.dumps(report.to_dict())
