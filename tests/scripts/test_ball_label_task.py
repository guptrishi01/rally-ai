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


SHA = "b" * 64


def _test_runs(tmp_path, *, split="test", checksums=None):
    """Three staged runs of one recording (one per detector), registered in a split."""
    labels_dir = tmp_path / "labels"
    benchmark.register_video(benchmark.BenchmarkConfig(labels_dir=labels_dir), SHA, split, "night")
    tracks = {
        "hybrid": _track(gone=[(5.0, 8.0), (25.0, 28.0)], end=60.0),
        "learned": _track(gone=[(5.0, 8.0), (25.0, 28.0), (12.0, 14.0)], end=60.0),
        "classic": _track(gone=[(5.0, 8.0), (25.0, 28.0)], end=60.0),
    }
    runs = {}
    for name in tracks:
        record = tracked_record()
        record.tracking["video"]["checksum"] = (checksums or {}).get(name, SHA)
        work = tmp_path / "work" / name
        work.mkdir(parents=True)
        record.tracking["run"] = {"work_folder": str(work)}
        review.save_pending(record, tmp_path / "staged" / name)
        runs[name] = tmp_path / "staged" / name / "m.json"
    return labels_dir, runs, tracks


def _make_test(labels_dir, runs, tracks, *extra):
    argv = ["make-test", "--labels-dir", str(labels_dir)]
    for name, path in runs.items():
        argv += ["--run", f"{name}={path}"]
    argv += ["--frames", "60", "--min-no-ball", "30", *extra]
    return ball_label_task.main(argv, loader=_loader(tracks))


def test_make_test_writes_a_blind_task_with_the_sampling_design(tmp_path, capsys):
    labels_dir, runs, tracks = _test_runs(tmp_path)
    assert _make_test(labels_dir, runs, tracks, "--note", "night") == 0
    out = capsys.readouterr().out
    assert "No-ball candidate frames" in out and "Open m.json" in out
    labels = benchmark.load_labels(labels_dir / "m.labels.json")
    task = ball_task.load_task(labels_dir / "m.task.json")
    assert labels["blind"] is True and labels["split"] == "test"
    assert labels["match"]["video"]["sha256"] == SHA
    assert all(s["stratum"] == {} for s in labels["samples"])
    assert task["version"] == 2 and task["video_sha256"] == SHA and task["split"] == "test"
    assert set(task["runs"]) == {"hybrid", "learned", "classic"}
    assert task["sources"]["classic"] == [str(tmp_path / "work" / "classic")]
    assert task["design"]["no_ball"]["achieved"] >= 30 and task["notes"] == ["night"]
    entries = task["entries"]
    assert len(entries) == len(labels["samples"])
    assert all(0 < e["sampling_probability"] <= 1 and e["run_id"] for e in entries)
    assert any(e["stratum"] == "control" for e in entries)
    assert any(e["primary_stratum"] == "presence_disagree" for e in entries)
    manifest = json.loads((labels_dir / "splits.json").read_text())
    assert list(manifest["matches"]) == [SHA]  # checked, never re-recorded
    # label a few frames and score: comparisons, false balls, population
    data = benchmark.load_labels(labels_dir / "m.labels.json")
    view = benchmark.tracker_view(review.load_pending(runs["hybrid"]), read_checkpoints=False)
    for sample in data["samples"][:9]:
        entry = next(e for e in entries if e["id"] == sample["id"])
        has = entry["predictions"]["hybrid"]["state"] != "none"
        benchmark.set_ball_label(
            data,
            view,
            sample["id"],
            visibility="visible" if has else "not_visible",
            x=900 if has else None,
            y=400 if has else None,
            pts=sample["pts"],
            by="t",
        )
    benchmark.save_labels(labels_dir / "m.labels.json", data)
    result_path = tmp_path / "r.json"
    assert (
        ball_label_task.main(
            [
                "score",
                str(labels_dir / "m.labels.json"),
                "--json",
                str(result_path),
                "--resamples",
                "100",
                "--min-no-ball",
                "1",
            ],
            loader=_loader(tracks),
        )
        == 0
    )
    result = json.loads(result_path.read_text())
    assert result["labelled"] == 9 and len(result["comparisons"]) == 3
    assert result["population"]["hybrid"]["recall"]["frames"] >= 0
    assert "Paired comparisons" in capsys.readouterr().out


def test_make_test_refuses_what_is_not_a_test_recording_or_not_one_recording(tmp_path, capsys):
    labels_dir, runs, tracks = _test_runs(tmp_path, split="train")
    assert _make_test(labels_dir, runs, tracks) == 2
    assert "train split" in capsys.readouterr().err
    assert not (labels_dir / "m.labels.json").exists()

    other = tmp_path / "other"
    labels_dir, runs, tracks = _test_runs(other, checksums={"classic": "c" * 64})
    assert _make_test(labels_dir, runs, tracks) == 2
    assert "not in the split manifest" in capsys.readouterr().err  # classic's video is unknown
    benchmark.register_video(
        benchmark.BenchmarkConfig(labels_dir=labels_dir), "c" * 64, "test", "x"
    )
    assert _make_test(labels_dir, runs, tracks) == 2
    assert "not of one recording" in capsys.readouterr().err


def test_make_test_checks_its_arguments(tmp_path, capsys):
    labels_dir, runs, tracks = _test_runs(tmp_path)
    one = {"hybrid": runs["hybrid"]}
    assert _make_test(labels_dir, one, tracks) == 2
    assert "two or more" in capsys.readouterr().err
    assert _make_test(labels_dir, runs, tracks, "--run", f"hybrid={runs['hybrid']}") == 2
    assert "given twice" in capsys.readouterr().err
    assert _make_test(labels_dir, runs, tracks, "--run", "bad") == 2
    assert _make_test(labels_dir, runs, tracks, "--label-run", "nope") == 2
    assert "not one of the --run names" in capsys.readouterr().err
    assert _make_test(labels_dir, runs, tracks, "--work", f"v9={tmp_path}") == 2
    assert "no --run" in capsys.readouterr().err
    stretches = tmp_path / "s.json"
    stretches.write_text(json.dumps([{"start": 100.0, "end": 110.0}]), encoding="utf-8")
    assert _make_test(labels_dir, runs, tracks, "--stretches", str(stretches)) == 2
    assert "nothing to label" in capsys.readouterr().err
    record = review.load_pending(runs["learned"])
    record.tracking["run"] = {}
    review.save_pending(record, runs["learned"].parent)
    assert _make_test(labels_dir, runs, tracks) == 2
    assert "--work learned=FOLDER" in capsys.readouterr().err
    assert (
        _make_test(labels_dir, runs, tracks, "--work", f"learned={tmp_path / 'work' / 'learned'}")
        == 0
    )
    # an existing label file with labels is never overwritten
    data = benchmark.load_labels(labels_dir / "m.labels.json")
    view = benchmark.tracker_view(review.load_pending(runs["hybrid"]), read_checkpoints=False)
    benchmark.set_ball_label(data, view, "b0001", visibility="not_visible", by="t")
    benchmark.save_labels(labels_dir / "m.labels.json", data)
    assert _make_test(labels_dir, runs, tracks, "--work", f"learned={tmp_path}") == 2
    assert "already holds labels" in capsys.readouterr().err
    imported = tracked_record()
    imported.tracking = None
    review.save_pending(imported, tmp_path / "imported")
    bad = {**runs, "classic": tmp_path / "imported" / "m.json"}
    assert _make_test(labels_dir, bad, tracks) == 2
    assert "not staged by the tracker" in capsys.readouterr().err


# -- label files bound to the recording ---------------------------------------


def test_make_test_never_reuses_another_recordings_file_of_the_same_name(tmp_path, capsys):
    labels_dir, runs, tracks = _test_runs(tmp_path)
    # Another test recording's blind file already holds the plain name, with labels.
    other = tracked_record()
    other.tracking["video"]["checksum"] = "e" * 64
    settings = benchmark.BenchmarkConfig(labels_dir=labels_dir)
    data = benchmark.new_label_file(
        other, benchmark.TrackerView(rows=[], host="H", guest="G"), [], split="test",
        config=settings,
    )
    benchmark.save_labels(labels_dir / "m.labels.json", data)
    before = (labels_dir / "m.labels.json").read_bytes()
    assert _make_test(labels_dir, runs, tracks) == 0
    keyed = labels_dir / f"m.{SHA[:12]}.labels.json"
    assert benchmark.load_labels(keyed)["match"]["video"]["sha256"] == SHA
    assert (labels_dir / f"m.{SHA[:12]}.task.json").exists()
    assert (labels_dir / "m.labels.json").read_bytes() == before
    assert str(keyed) in capsys.readouterr().out
    # The keyed file is now this recording's: a second task is refused once labelled.
    labelled = benchmark.load_labels(keyed)
    labelled["ball"].append(
        {"sample": labelled["samples"][0]["id"], "visibility": "not_visible", "x": None,
         "y": None, "pts": labelled["samples"][0]["pts"], "source": "labeller", "by": "t",
         "at": "2026-12-10T00:00:00+00:00"}
    )
    benchmark.save_labels(keyed, labelled)
    assert _make_test(labels_dir, runs, tracks) == 2
    assert "already holds labels" in capsys.readouterr().err


def test_make_records_the_recording_on_its_task_file(tmp_path):
    status, path, _, _ = _make(tmp_path)
    assert status == 0
    task = ball_task.load_task(tmp_path / "labels" / "m.task.json")
    assert task["video_sha256"] is None  # the synthetic record carries no SHA-256


def test_score_refuses_a_mismatched_task_or_staged_match_and_notes_an_older_file(
    tmp_path, capsys
):
    labels_dir, runs, tracks = _test_runs(tmp_path)
    assert _make_test(labels_dir, runs, tracks) == 0
    capsys.readouterr()
    labels_path = labels_dir / "m.labels.json"
    task_path = labels_dir / "m.task.json"
    score = ["score", str(labels_path), "--resamples", "10", "--min-no-ball", "1"]
    # A staged match of another recording.
    other = tracked_record()
    other.tracking["video"]["checksum"] = "e" * 64
    review.save_pending(other, tmp_path / "other")
    assert ball_label_task.main(
        [*score, "--pending", str(tmp_path / "other" / "m.json")], loader=_loader(tracks)
    ) == 2
    assert "labels another recording" in capsys.readouterr().err
    # A staged match with no SHA-256: scored, with a note.
    review.save_pending(tracked_record(), tmp_path / "unhashed")
    assert ball_label_task.main(
        [*score, "--pending", str(tmp_path / "unhashed" / "m.json")], loader=_loader(tracks)
    ) == 0
    assert "carries no SHA-256" in capsys.readouterr().out
    # A task file for another recording (rewritten without printing it).
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["video_sha256"] = "e" * 64
    task_path.write_text(json.dumps(task), encoding="utf-8")
    assert ball_label_task.main(score, loader=_loader(tracks)) == 2
    assert "task file m.task.json is for another recording" in capsys.readouterr().err
    # An older label file naming no recording: scored by name, with a note.
    data = benchmark.load_labels(labels_path)
    data["match"]["video"]["sha256"] = None
    benchmark.save_labels(labels_path, data)
    assert ball_label_task.main(score, loader=_loader(tracks)) == 0
    assert "never used for training" in capsys.readouterr().out
