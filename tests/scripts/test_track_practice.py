"""Tests for the practice CLIs' plumbing. Nothing is tracked here."""

from __future__ import annotations

import json

import pytest

from scripts import eval_practice, track_practice
from tracking.practice.pipeline import PracticeError, PracticeProgress

SESSION = {
    "kind": "practice_session",
    "video": {"name": "wall.mp4", "range": [0.0, 100.0]},
    "hits": [
        {
            "pts": t,
            "provenance": "measured",
            "stroke": {"stroke": {"value": "Forehand"}, "side": {"value": "forehand"}},
        }
        for t in (10.0, 11.5, 13.0)
    ],
    "rallies": [{"start": 10.0}],
    "stats": {
        "hits": 3,
        "hits_by_provenance": {"measured": 3, "interpolated": 0, "inferred": 0},
        "hits_confirmed_by_sound": 2,
        "rallies": 1,
        "hits_per_rally": {"mean": 3.0, "median": 3.0, "longest": 3, "lengths": [3]},
        "tempo_seconds": {"n": 2, "median": 1.5, "mean": 1.5, "iqr": 0.0, "cv": 0.0},
        "strokes": {"Forehand": 3},
        "sides": {"forehand": 3},
        "position_m": {"n": 3, "median": [0.1, 5.0], "std": [0.2, 0.3]},
    },
    "ball": {"rally_coverage": 0.8},
    "player": {"found": 0.95},
    "not_measured": ["Ball speed: not measured."],
    "notes": ["A note."],
}
TRUTH = {"blocks": [{"label": "forehands", "stroke": "forehand", "start": 5, "hits": 3}]}


class FakePipeline:
    """Records the run and writes a canned session."""

    def __init__(self, out, error=None):
        self.out, self.error, self.calls = out, error, []

    def __call__(self, config, stages):
        self.config, self.stages = config, stages
        return self

    def run(self, video, **kwargs):
        self.calls.append((video, kwargs))
        if self.error is not None:
            raise self.error
        kwargs["progress"](PracticeProgress("tracking", 0.5, "halfway"))
        path = self.out / "wall_0.0-100.0.practice.json"
        path.write_text(json.dumps(SESSION), encoding="utf-8")
        return path


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "wall.mp4"
    path.write_bytes(b"x")
    return path


def test_a_run_is_reported_and_scored(tmp_path, video, monkeypatch, capsys):
    fake = FakePipeline(tmp_path)
    monkeypatch.setattr(track_practice, "PracticePipeline", fake)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps(TRUTH))
    marks = tmp_path / "marks.json"
    marks.write_text(json.dumps({"marks": [{"image": [1, 2], "metres": [3, 4]}]}))
    keypoints = tmp_path / "court.json"
    keypoints.write_text(json.dumps({"near_baseline:left_singles": [1, 2]}))
    code = track_practice.main(
        [str(video), "--start", "0:05", "--end", "100", "--hand", "left", "--no-pose",
         "--no-auto-calibration", "--truth", str(truth), "--floor-marks", str(marks),
         "--keypoints", str(keypoints), "--force"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[tracking 50%] halfway" in out and "Hits: 3 (3 seen" in out
    assert "Where you stood" in out and "NOT MEASURED: Ball speed" in out
    assert "recall 100%" in out
    assert (tmp_path / "wall_0.0-100.0.validation.json").is_file()
    _, kwargs = fake.calls[0]
    assert kwargs["start"] == 5.0 and kwargs["end"] == 100.0 and kwargs["force"]
    assert len(kwargs["floor_marks"][0]) == 1 and kwargs["keypoints"] is not None
    assert fake.config.handedness == "left"
    assert not fake.stages.use_pose and not fake.stages.try_automatic_calibration


def test_problems_exit_with_a_message(tmp_path, video, monkeypatch, capsys):
    with pytest.raises(SystemExit) as stop:
        track_practice.main([str(tmp_path / "missing.mp4")])
    assert stop.value.code == 2
    failing = FakePipeline(tmp_path, PracticeError("no"))
    monkeypatch.setattr(track_practice, "PracticePipeline", failing)
    with pytest.raises(SystemExit) as stop:
        track_practice.main([str(video)])
    assert stop.value.code == 2 and "error: no" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        track_practice.main([str(video), "--start", "later"])


def test_a_session_without_tempo_or_positions_still_prints(tmp_path, video, monkeypatch, capsys):
    bare = dict(SESSION, stats={**SESSION["stats"], "tempo_seconds": None})
    bare["stats"].pop("position_m")
    bare["ball"] = {"rally_coverage": None}
    lines = track_practice.summary_lines(bare)
    assert not any(line.startswith("Tempo") for line in lines)
    assert any("Ball seen in 0%" in line for line in lines)


def test_eval_practice(tmp_path, capsys):
    session = tmp_path / "s.practice.json"
    session.write_text(json.dumps(SESSION))
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps(TRUTH))
    out = tmp_path / "report.json"
    assert eval_practice.main(
        [str(session), str(truth), "--out", str(out), "--measured-only", "--tolerance", "0.1"]
    ) == 0
    report = json.loads(out.read_text())
    assert report["settings"] == {"match_tolerance": 0.1, "measured_only": True}
    assert "[forehands]" in capsys.readouterr().out
    truth.write_text("{bad")
    with pytest.raises(SystemExit) as stop:
        eval_practice.main([str(session), str(truth)])
    assert stop.value.code == 2


def test_the_printed_summary_says_what_positions_are_in_as_the_laptop_does():
    from tracking.practice.positions import positions_statement

    for calibration in ({"plane": None}, {"mode": "court_auto", "plane": {"mode": "court_auto"}}):
        session = dict(SESSION, calibration=calibration)
        lines = track_practice.summary_lines(session)
        assert f"Positions: {positions_statement(session)}" in lines
