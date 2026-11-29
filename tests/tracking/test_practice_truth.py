"""Tests for the practice truth file and the evaluator that scores against it."""

from __future__ import annotations

import json

import pytest

from tracking.practice import truth as t


def _hit(pts, stroke="Forehand", side="forehand", provenance="measured"):
    return {
        "pts": pts,
        "provenance": provenance,
        "stroke": {
            "stroke": {"value": stroke},
            "side": None if side is None else {"value": side},
        },
    }


def _session(hits, rallies=(), video_range=(0.0, 300.0)):
    return {
        "video": {"name": "wall.mp4", "range": list(video_range)},
        "hits": hits,
        "rallies": list(rallies),
    }


def test_times_are_read_in_seconds_or_clock_form():
    assert t.parse_time(42.5, "x") == 42.5
    assert t.parse_time("42.5", "x") == 42.5
    assert t.parse_time("0:42", "x") == 42.0
    assert t.parse_time("1:02:03.5", "x") == 3723.5
    for bad in ("soon", True, -1, "1:xx"):
        with pytest.raises(t.TruthError):
            t.parse_time(bad, "start")


def test_a_truth_file_is_read_and_its_ends_filled_in(tmp_path):
    data = {
        "video": "wall.mp4",
        "handedness": "left",
        "blocks": [
            {"label": "backhands", "stroke": "Backhand", "start": "1:00", "hits": 3, "misses": 1},
            {"label": "forehands", "stroke": "forehand", "start": 10, "end": 50, "hits": 30},
            {"stroke": "forehand volley", "start": 70, "hit_times": [72, 71.0]},
            {"stroke": "mixed", "start": "2:00"},
        ],
    }
    path = tmp_path / "truth.json"
    path.write_text(json.dumps(data))
    truth = t.load_truth(path)
    assert [b.label for b in truth.blocks] == ["forehands", "backhands", "block 3", "block 4"]
    assert truth.handedness == "left" and truth.video == "wall.mp4"
    volley = truth.blocks[2]
    assert volley.stroke == "forehand_volley" and volley.hit_times == (71.0, 72.0)
    assert volley.hits == 2
    ends = [b.end for b in truth.resolved(300.0)]
    assert ends == [50.0, 70.0, 120.0, 300.0]


@pytest.mark.parametrize(
    "blocks, message",
    [
        ([], "non-empty"),
        ([5], "expected an object"),
        ([{"stroke": "lob", "start": 1}], "not one of"),
        ([{"stroke": "forehand"}], "Spoken cues are not detected"),
        ([{"stroke": "forehand", "start": 5, "end": 2}], "must come after"),
        ([{"stroke": "forehand", "start": 5, "hit_times": 3}], "must be a list"),
        ([{"stroke": "forehand", "start": 5, "hits": 2, "hit_times": [6]}], "hit_times are"),
        ([{"stroke": "forehand", "start": 5, "hits": -1}], "whole number"),
        ([{"stroke": "forehand", "start": 5, "hits": 2, "misses": 3}], "more misses"),
        (
            [{"stroke": "forehand", "start": 5, "end": 20}, {"stroke": "backhand", "start": 10}],
            "overlap",
        ),
    ],
)
def test_bad_truth_is_refused_with_what_to_fix(blocks, message):
    with pytest.raises(t.TruthError, match=message):
        t.read_truth({"blocks": blocks})


def test_bad_truth_files(tmp_path):
    with pytest.raises(t.TruthError, match="handedness"):
        t.read_truth({"blocks": [{"stroke": "forehand", "start": 1}], "handedness": "both"})
    path = tmp_path / "truth.json"
    path.write_text("{oops")
    with pytest.raises(t.TruthError, match="not valid JSON"):
        t.load_truth(path)
    path.write_text("[]")
    with pytest.raises(t.TruthError, match="JSON object"):
        t.load_truth(path)


def test_count_only_scores_are_upper_bounds_and_strokes_are_scored_per_block():
    truth = t.read_truth(
        {
            "blocks": [
                {"label": "forehands", "stroke": "forehand", "start": 0, "hits": 4, "misses": 1},
                {"label": "backhands", "stroke": "backhand", "start": 100, "hits": 2},
            ]
        }
    )
    hits = [
        _hit(10.0),
        _hit(11.0),
        _hit(12.0, stroke="unknown"),
        _hit(13.0, stroke="Backhand", side="backhand"),
        _hit(14.0, stroke="unknown", side=None),
        _hit(101.0, stroke="Backhand", side="backhand"),
    ]
    rallies = [{"start": 10.0}, {"start": 13.0}, {"start": 101.0}]
    report = t.evaluate(_session(hits, rallies), truth)
    fh, bh = report["blocks"]
    assert fh["hits"]["true"] == 4 and fh["hits"]["detected"] == 5
    assert fh["hits"]["recall"] == 1.0 and fh["hits"]["precision"] == 0.8
    assert fh["hits"]["count_error"] == 1 and "upper bounds" in fh["hits"]["method"]
    strokes = fh["strokes"]
    assert strokes["named"] == 3 and strokes["named_correctly"] == 2
    assert strokes["accuracy_when_named"] == 0.667 and strokes["unknown_share"] == 0.4
    assert strokes["side_told"] == 4 and strokes["side_correct"] == 3
    assert fh["rallies"] == {"detected": 2, "misses_plus_one": 2}
    assert fh["timing"]["tempo_seconds"]["median"] == 1.0
    assert bh["hits"]["recall"] == 0.5 and bh["strokes"]["accuracy_when_named"] == 1.0
    assert report["totals"]["true_hits"] == 6 and report["totals"]["matched_hits"] == 5
    assert report["totals"]["stroke_accuracy_when_named"] == 0.75
    text = t.format_report(report)
    assert "[forehands]" in text and "recall 100%" in text and "side right 3/4" in text


def test_marked_hit_times_give_exact_precision_recall_and_timing():
    truth = t.read_truth(
        {"blocks": [{"stroke": "volley", "start": 0, "hit_times": [1.0, 2.0, 3.0, 4.0]}]}
    )
    hits = [
        _hit(1.05, "Forehand Volley"),
        _hit(2.1, "Backhand Volley", "backhand"),
        _hit(2.9, "Forehand"),
        _hit(9.0, "unknown"),
    ]
    report = t.evaluate(_session(hits), truth, t.EvaluationConfig(match_tolerance=0.2))
    block = report["blocks"][0]
    assert block["hits"]["matched"] == 3
    assert block["hits"]["recall"] == 0.75 and block["hits"]["precision"] == 0.75
    assert block["timing"]["median_error_seconds"] == pytest.approx(0.1)
    assert block["timing"]["true_tempo_seconds"]["median"] == 1.0
    assert block["strokes"]["named_correctly"] == 2 and block["strokes"]["side_truth"] is None
    assert "side_told" not in block["strokes"]
    assert "timing error" in t.format_report(report)


def test_what_is_not_scored_is_said():
    truth = t.read_truth(
        {
            "blocks": [
                {"label": "free", "stroke": "mixed", "start": 0},
                {"label": "late", "stroke": "forehand", "start": 250, "end": 400, "hits": 10},
            ]
        }
    )
    hits = [_hit(10.0, provenance="inferred"), _hit(260.0)]
    report = t.evaluate(_session(hits), truth, t.EvaluationConfig(measured_only=True))
    free, late = report["blocks"]
    assert free["hits"] is None and free["strokes"] is None
    assert any("no true count" in r for r in free["not_scored"])
    assert any("mixed block" in r for r in free["not_scored"])
    assert any("only 0.0-300.0s was tracked" in r for r in late["not_scored"])
    # A partly tracked block is not added to the totals.
    assert report["totals"]["true_hits"] == 0 and report["totals"]["recall"] is None
    assert free["timing"]["tempo_seconds"] is None
    assert "not scored" in t.format_report(report)


def test_match_times_pairs_one_to_one():
    assert t.match_times([1.0, 1.05], [1.02], 0.1) == [(1.0, 1.02)]
    assert t.match_times([1.0], [5.0], 0.1) == []
