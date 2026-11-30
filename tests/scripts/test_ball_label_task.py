"""Tests for the ball_label_task CLI: make a blind task, then score detectors on it."""

from __future__ import annotations

import json

import numpy as np

from scripts import ball_label_task
from swingvision_import import review
from tests.swingvision_import.tracked_match import tracked_record
from tracking import ball_task, benchmark
from tracking.benchmark import BallLookup

FPS = 60.0


def _track(y=400.0, gone=(), start=0.0, end=40.0):
    frames = np.arange(int(start * FPS), int(end * FPS))
    pts = frames / FPS
    state = np.ones(len(frames), dtype=np.int8)
    xy = np.tile([900.0, y], (len(frames), 1))
    for low, high in gone:
        inside = (pts >= low) & (pts < high)
        state[inside] = 0
        xy[inside] = np.nan
    return BallLookup(frames, pts, state, np.full(len(frames), 0.9), xy)


def _loader(tracks):
    def load(folder):
        name = folder.name
        if name == "empty":
            return None, [], []
        return tracks[name], [{"pts": 11.0}], []

    return load


def _setup(tmp_path):
    pending = tmp_path / "pending"
    record = tracked_record()
    review.save_pending(record, pending)
    stretches = tmp_path / "stretches.json"
    stretches.write_text(
        json.dumps(
            [
                {"block": "b05", "start": 10.0, "end": 14.0, "name": "p1"},
                {"block": "b14", "start": 20.0, "end": 26.0},
            ]
        ),
        encoding="utf-8",
    )
    runs = tmp_path / "runs"
    for name in ("classic", "v2", "nested", "empty"):
        (runs / name).mkdir(parents=True, exist_ok=True)
    (runs / "nested" / "v2b").mkdir(exist_ok=True)
    (runs / "nested" / "v2b" / "chunk_0000.pkl").write_bytes(b"")
    tracks = {
        "classic": _track(),
        "v2": _track(gone=[(11.0, 12.0)], end=15.0),
        "v2b": _track(gone=[(22.0, 23.0)], start=15.0),
    }
    return pending / "m.json", stretches, runs, tracks


def _make(tmp_path, *extra):
    path, stretches, runs, tracks = _setup(tmp_path)
    argv = [
        "make",
        str(path),
        "--labels-dir",
        str(tmp_path / "labels"),
        "--stretches",
        str(stretches),
        "--source",
        f"classic={runs / 'classic'}",
        "--source",
        f"v2={runs / 'v2'}",
        "--source",
        f"v2={runs / 'nested'}",
        "--pair",
        "classic,v2",
        "--frames",
        "40",
        "--block-weight",
        "b05=2",
        *extra,
    ]
    return ball_label_task.main(argv, loader=_loader(tracks)), path, runs, tracks


def test_make_writes_a_blind_label_file_and_a_hidden_task_file(tmp_path, capsys):
    status, path, _, _ = _make(tmp_path, "--note", "synthetic")
    assert status == 0
    labels = benchmark.load_labels(tmp_path / "labels" / "m.labels.json")
    task = ball_task.load_task(tmp_path / "labels" / "m.task.json")
    assert labels["blind"] is True and labels["split"] == "test"
    assert labels["sampling"]["strata"] == {}
    assert all(s["stratum"] == {} for s in labels["samples"])
    assert len(labels["samples"]) == len(task["entries"]) >= 40
    assert set(task["counts"]["by_block"]) == {"b05", "b14"}
    assert task["counts"]["by_stratum"]["disagree"] > 0
    assert task["notes"] == ["synthetic"]
    assert "frames in" in capsys.readouterr().out
    assert json.loads((tmp_path / "labels" / "splits.json").read_text())["matches"]


def test_make_refuses_to_overwrite_labels_and_bad_arguments(tmp_path, capsys):
    status, path, runs, tracks = _make(tmp_path)
    labels_path = tmp_path / "labels" / "m.labels.json"
    status, *_ = _make(tmp_path)  # no labels yet: remade freely
    assert status == 0
    data = benchmark.load_labels(labels_path)
    record = review.load_pending(path)
    view = benchmark.tracker_view(record, read_checkpoints=False)
    benchmark.set_ball_label(data, view, "b0001", visibility="not_visible", by="t")
    benchmark.save_labels(labels_path, data)
    status, *_ = _make(tmp_path)
    assert status == 2 and "already holds labels" in capsys.readouterr().err
    base = [
        "make",
        str(path),
        "--labels-dir",
        str(tmp_path / "l2"),
        "--stretches",
        str(tmp_path / "stretches.json"),
    ]
    loader = _loader(tracks)
    assert ball_label_task.main([*base, "--source", "bad"], loader=loader) == 2
    assert (
        ball_label_task.main(
            [*base, "--source", f"a={runs / 'classic'}", "--pair", "a"], loader=loader
        )
        == 2
    )
    assert ball_label_task.main([*base, "--source", f"a={runs / 'empty'}"], loader=loader) == 2
    assert "No readable ball checkpoints" in capsys.readouterr().err
    imported = tracked_record(pending_name="imported.json")
    imported.tracking = None
    review.save_pending(imported, path.parent)
    assert (
        ball_label_task.main(
            [
                "make",
                str(path.parent / "imported.json"),
                "--labels-dir",
                str(tmp_path / "l3"),
                "--stretches",
                str(tmp_path / "stretches.json"),
            ],
            loader=loader,
        )
        == 2
    )


def test_make_takes_hit_times_from_an_export(tmp_path, monkeypatch):
    class Shot:
        def __init__(self, t):
            self.video_time = t

    class Parser:
        def __init__(self, config):
            pass

        def parse(self, path):
            return type("Export", (), {"shots": [Shot(9.0), Shot(None)]})()

    monkeypatch.setattr(ball_label_task, "SwingVisionParser", Parser)
    status, *_ = _make(tmp_path, "--export", str(tmp_path / "x.xlsx"), "--clock-offset", "2.0")
    assert status == 0
    task = ball_task.load_task(tmp_path / "labels" / "m.task.json")
    event_frames = [e for e in task["entries"] if "event" in e["tags"]]
    assert any(abs(e["pts"] - 11.0) < 0.06 for e in event_frames)


def test_score_reads_every_detector_and_a_later_one(tmp_path, capsys):
    _, path, runs, tracks = _make(tmp_path)
    labels_path = tmp_path / "labels" / "m.labels.json"
    data = benchmark.load_labels(labels_path)
    view = benchmark.tracker_view(review.load_pending(path), read_checkpoints=False)
    for sample in data["samples"][:6]:
        benchmark.set_ball_label(
            data,
            view,
            sample["id"],
            visibility="visible",
            x=901,
            y=401,
            pts=sample["pts"],
            by="smoke-test",
        )
    benchmark.save_labels(labels_path, data)
    (runs / "v3").mkdir()
    tracks["v3"] = _track(y=800.0)
    out = tmp_path / "result.json"
    status = ball_label_task.main(
        [
            "score",
            str(labels_path),
            "--source",
            f"v3={runs / 'v3'}",
            "--pending",
            str(path),
            "--json",
            str(out),
        ],
        loader=_loader(tracks),
    )
    assert status == 0
    result = json.loads(out.read_text())
    assert set(result["detectors"]) == {"classic", "v2", "v3"}
    assert result["labelled"] == 6
    assert result["detectors"]["classic"]["all"]["within_5px"]["recall"]["hits"] == 6
    assert result["detectors"]["v3"]["all"]["within_10px"]["recall"]["hits"] == 0
    assert "half:far" in result["detectors"]["classic"]
    assert "Results written" in capsys.readouterr().out
    assert (
        ball_label_task.main(
            ["score", str(labels_path), "--task", str(tmp_path / "missing.json")],
            loader=_loader(tracks),
        )
        == 2
    )
