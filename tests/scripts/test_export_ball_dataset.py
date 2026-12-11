"""Tests for the export_ball_dataset CLI. No real video is decoded."""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
import pytest

from scripts import export_ball_dataset as export
from swingvision_import import review
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from tracking import benchmark, dataset, stitch
from tracking import video as video_stage
from tracking.pipeline import CheckpointStore
from tracking.video import VideoFrame


def _ball(start=5.0, count=10):
    states = np.array([1, 1, 0, 1, 2, 1, 1, 1, 0, 1], dtype=np.int8)[:count]
    xy = np.column_stack([np.arange(count) + 10.0, np.arange(count) + 20.0])
    return stitch.CompactBallTrack(
        frame_numbers=np.arange(count) + int(start * 10),
        frame_pts=np.arange(count) / 10.0 + start,
        state=states,
        confidence=np.where(states > 0, 0.8, 0.0),
        image_xy=xy,
        segment=np.where(states > 0, 0, -1),
        image_size=(64, 36),
        source="motion-ball",
    )


def _chunk(index, ball, last=False):
    window = stitch.ChunkWindow(index, 0.0, 1.0, 0.0, 1.0, last)
    return stitch.ChunkResult(
        window, (), (), (), ball, (), (), (), 0, (), {}, None, 0, None, False, 0.0, b"", "x"
    )


def _stage(tmp_path, work):
    point = PointRecord(1, 1, True, True, "winner", source_point_number=3, confirmed_by="human")
    record = MatchRecord(
        date="2026-08-21",
        opponent="Opp",
        result="W",
        sets=[SetRecord(set_number=1, games_won=1, games_lost=0, points=[point])],
    )
    record.tracking = {
        "attempts": [
            {"number": 3, "kind": "served", "start": 5.5, "end": 5.6},
            {"number": 4, "kind": "served", "start": 50.0, "end": 51.0},
        ],
        "run": {"work_folder": str(work)},
        "video": {"path": str(tmp_path / "match.mp4"), "name": "match.mp4", "checksum": "d" * 64},
        "models": {"ball": "motion-ball"},
        "calibration": {"image_size": [64, 36]},
    }
    record.pending_name = "2026-08-21_Opp.json"
    return review.save_pending(record, tmp_path)


def _register(split="train", config=None):
    """Registers the staged stand-in recording ("d" * 64) deliberately, as a user would.

    Without `config` it goes into the default labels folder, which
    conftest points at a temporary folder.
    """
    benchmark.register_video(config or benchmark.BenchmarkConfig(), "d" * 64, split, "m")


def test_a_runs_checkpoints_give_the_whole_ball_track(tmp_path):
    store = CheckpointStore(tmp_path / "work")
    store.save_chunk(_chunk(0, _ball(5.0)))
    store.save_chunk(_chunk(1, _ball(50.0), last=True))
    (tmp_path / "work" / "chunk_0002.pkl").write_bytes(b"not a checkpoint")
    ball = export.load_ball_track(tmp_path / "work")
    assert len(ball.frame_pts) == 20


def test_no_checkpoints_is_a_clear_error(tmp_path, capsys):
    staged = _stage(tmp_path, tmp_path / "missing")
    _register()
    assert export.main([str(staged), str(tmp_path / "out")]) == 2
    assert "No chunk checkpoints" in capsys.readouterr().err


def test_labels_manifest_and_labelled_frames_are_written(tmp_path, capsys):
    store = CheckpointStore(tmp_path / "work")
    store.save_chunk(_chunk(0, _ball(5.0), last=True))
    staged = _stage(tmp_path, tmp_path / "work")
    asked = []

    def reader(video, start, end):
        asked.append((video.name, round(start, 2), round(end, 2)))
        for k in range(10):
            pts = 5.0 + k / 10.0
            if start <= pts <= end:
                yield VideoFrame(pts, np.full((36, 64, 3), 40 * (k % 6), dtype=np.uint8))

    out = tmp_path / "out"
    _register("val")
    assert export.main([str(staged), str(out), "--split", "val"], reader=reader) == 0
    printed = capsys.readouterr().out
    assert "pseudo-labels" in printed
    rows = dataset.read_labels(out / "labels.csv")
    assert {r.clip for r in rows} == {"p0003"} and all(r.split == "val" for r in rows)
    images = sorted(p.name for p in (out / "frames" / "p0003").iterdir())
    assert images == [f"{r.frame:07d}.jpg" for r in rows if r.visibility == 1]
    assert asked == [("match.mp4", 4.95, 5.95)]
    data = json.loads((out / "manifest.json").read_text())
    assert data["video"]["sha256"] == "d" * 64 and data["detector"] == "motion-ball"


def test_corrections_and_review_filters_reach_the_export(tmp_path):
    store = CheckpointStore(tmp_path / "work")
    store.save_chunk(_chunk(0, _ball(5.0), last=True))
    staged = _stage(tmp_path, tmp_path / "work")
    out = tmp_path / "out"
    _register()
    assert export.main([str(staged), str(out), "--frames", "none"]) == 0
    labels = out / "labels.csv"
    with labels.open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    table[0].update(label_source="human", x="33.000", y="44.000", visibility="1")
    fixed = out / "fixed.csv"  # beside the export's manifest.json, which names the recording
    with fixed.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=dataset.LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    args = [str(staged), str(out), "--frames", "none", "--corrections", str(fixed)]
    assert export.main([*args, "--confirmed-only"]) == 0
    rows = dataset.read_labels(labels)
    assert rows[0].label_source == "human" and rows[0].x == 33.0
    data = json.loads((out / "manifest.json").read_text())
    assert data["by_source"]["human"] == 1


def test_all_frames_can_be_written_or_none(tmp_path):
    rows = dataset.pseudo_labels(_ball(5.0), [dataset.Clip("p0003", 5.0, 5.95, 3, False)])
    assert export.write_frames(tmp_path / "v.mp4", rows, tmp_path, "none") == 0

    def reader(_video, start, end):
        for k in range(10):
            yield VideoFrame(5.0 + k / 10.0, np.zeros((4, 4, 3), dtype=np.uint8))
        yield VideoFrame(99.0, np.zeros((4, 4, 3), dtype=np.uint8))

    assert export.write_frames(tmp_path / "v.mp4", rows, tmp_path, "all", reader) == 10


def _human_labels(tmp_path, split):
    """A benchmark label file with one seen ball and one "not visible"."""
    common = {"source": "labeller", "by": "me", "at": "2026-11-27T10:00:00+00:00"}
    data = {
        "format": "rally-ai-benchmark-labels",
        "version": 1,
        "split": split,
        "match": {"key": "2026-08-21_Opp", "video": {"sha256": "d" * 64}},
        "created": common["at"],
        "updated": common["at"],
        "samples": [],
        "ball": [
            {**common, "sample": "b1", "frame": 50, "pts": 5.0, "visibility": "visible",
             "x": 30.0, "y": 31.0},
            {**common, "sample": "b2", "frame": 52, "pts": 5.2, "visibility": "not_visible",
             "x": None, "y": None},
        ],
        "events": [],
        "windows": [],
        "points": [],
    }
    path = tmp_path / f"{split}.labels.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_human_benchmark_labels_outrank_the_trackers_and_test_labels_never_train(
    tmp_path, capsys
):
    store = CheckpointStore(tmp_path / "work")
    store.save_chunk(_chunk(0, _ball(5.0), last=True))
    staged = _stage(tmp_path, tmp_path / "work")
    out = tmp_path / "out"
    _register()
    refused = export.main(
        [str(staged), str(out), "--frames", "none", "--human-labels",
         str(_human_labels(tmp_path, "test"))]
    )
    assert refused == 2
    assert "test set" in capsys.readouterr().err
    args = [str(staged), str(out), "--frames", "none", "--tracknet-csv"]
    assert export.main([*args, "--human-labels", str(_human_labels(tmp_path, "train"))]) == 0
    rows = {r.frame: r for r in dataset.read_labels(out / "labels.csv")}
    assert (rows[50].label_source, rows[50].x) == ("human", 30.0)
    assert (rows[52].label_source, rows[52].visibility) == ("human", 0)  # a real negative
    assert rows[51].label_source == "tracker-measured"
    assert (out / "human_tracknet.csv").read_text(encoding="utf-8").splitlines() == [
        "Frame,Visibility,X,Y",
        "50,1,30.00,31.00",
        "52,0,,",
    ]


def test_a_persons_not_visible_frames_get_images_too(tmp_path):
    rows = [
        dataset.LabelRow("p1", 1, 5.0, "frames/p1/0000001.jpg", 0, None, None, dataset.HUMAN,
                         None, 1, False, "train"),
        dataset.LabelRow("p1", 2, 5.1, "frames/p1/0000002.jpg", -1, None, None,
                         dataset.UNLABELLED, None, 1, False, "train"),
    ]

    def reader(_video, start, end):
        for pts in (5.0, 5.1):
            yield VideoFrame(pts, np.zeros((4, 4, 3), dtype=np.uint8))

    assert export.write_frames(tmp_path / "v.mp4", rows, tmp_path, "labelled", reader) == 1


# -- the split guard ---------------------------------------------------------


def _bench(tmp_path):
    return benchmark.BenchmarkConfig(labels_dir=tmp_path / "bench")


def _ready(tmp_path):
    store = CheckpointStore(tmp_path / "work")
    store.save_chunk(_chunk(0, _ball(5.0), last=True))
    return _stage(tmp_path, tmp_path / "work")


def _args(tmp_path, staged, *extra):
    return [str(staged), str(tmp_path / "out"), "--frames", "none",
            "--labels-dir", str(tmp_path / "bench"), *extra]


def test_a_test_split_match_is_refused_for_training_even_with_no_human_labels(
    tmp_path, capsys
):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "test", "match one")
    for split in ("train", "val"):
        assert export.main(_args(tmp_path, staged, "--split", split)) == 2
        err = capsys.readouterr().err
        assert "'match one'" in err and "test split" in err and f"for {split}" in err
    assert not (tmp_path / "out").exists()  # no row, no image, no manifest


def test_the_guard_runs_before_the_checkpoints_are_even_read(tmp_path, capsys):
    staged = _stage(tmp_path, tmp_path / "missing")
    benchmark.register_video(_bench(tmp_path), "d" * 64, "test", "m")
    assert export.main(_args(tmp_path, staged)) == 2
    assert "test split" in capsys.readouterr().err


def test_a_test_match_still_exports_as_the_test_set(tmp_path):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "test", "m")
    assert export.main(_args(tmp_path, staged, "--split", "test")) == 0
    rows = dataset.read_labels(tmp_path / "out" / "labels.csv")
    assert rows and all(r.split == "test" for r in rows)
    data = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert data["split"] == "test" and data["split_manifest"]["was_recorded"] is True


def test_a_match_recorded_under_its_staged_name_is_found_too(tmp_path, capsys):
    staged = _ready(tmp_path)
    bench = _bench(tmp_path)
    manifest = benchmark.read_manifest(bench)
    manifest["matches"]["2026-08-21_Opp"] = {"split": "test", "match": "2026-08-21_Opp"}
    benchmark.manifest_path(bench).parent.mkdir(parents=True)
    benchmark.manifest_path(bench).write_text(json.dumps(manifest))
    assert export.main(_args(tmp_path, staged)) == 2
    assert "test split" in capsys.readouterr().err
    # ...and is not quietly recorded again as train under its checksum.
    assert set(benchmark.read_manifest(bench)["matches"]) == {"2026-08-21_Opp"}


def test_a_record_without_a_checksum_is_looked_up_by_hashing_its_video(tmp_path, capsys):
    staged = _ready(tmp_path)
    record = review.load_pending(staged)
    record.tracking["video"]["checksum"] = None
    review.save_pending(record, tmp_path)
    video = tmp_path / "match.mp4"
    video.write_bytes(b"tiny stand-in recording")
    sha = video_stage.file_checksum(video)
    benchmark.register_video(_bench(tmp_path), sha, "test", "m")
    assert export.main(_args(tmp_path, staged)) == 2
    assert "test split" in capsys.readouterr().err
    assert export.main(_args(tmp_path, staged, "--split", "test")) == 0
    data = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert data["video"]["sha256"] == sha
    assert data["split_manifest"]["checksum_from"] == "hashed the video"


def test_merged_rows_from_another_split_are_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    _register(config=_bench(tmp_path))
    before = _manifest_bytes(tmp_path)
    (tmp_path / "old").mkdir()
    leaked = tmp_path / "old" / "leaked.csv"
    # Its export manifest claims this recording and train; its rows say test.
    (tmp_path / "old" / "manifest.json").write_text(
        json.dumps({"video": {"sha256": "d" * 64}, "split": "train"})
    )
    dataset.write_labels(
        leaked,
        [dataset.LabelRow("p0003", 50, 5.0, "frames/p0003/0000050.jpg", 1, 1.0, 2.0,
                          dataset.HUMAN, None, 3, True, "test")],
    )
    assert export.main(_args(tmp_path, staged, "--corrections", str(leaked))) == 2
    assert "test split, not train" in capsys.readouterr().err
    assert _manifest_bytes(tmp_path) == before  # nothing recorded


def test_a_human_label_file_of_another_split_is_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    _register(config=_bench(tmp_path))
    labels = _human_labels(tmp_path, "val")
    assert export.main(_args(tmp_path, staged, "--human-labels", str(labels))) == 2
    assert "label file is for the val split" in capsys.readouterr().err


def test_the_final_check_rereads_the_manifest(tmp_path):
    record = review.load_pending(_ready(tmp_path))
    bench = _bench(tmp_path)
    benchmark.register_video(bench, "d" * 64, "test", "m")
    with pytest.raises(benchmark.LabelFileError, match="test split"):
        export.check_final_rows(bench, record, [], "train", checksum=None, human=None)


# -- exclusions --------------------------------------------------------------


def _exclusions(tmp_path, sha="d" * 64, start=5.2, end=5.3):
    path = tmp_path / "exclusions.json"
    span = {"start_seconds": start, "end_seconds": end, "reason": "blind task",
            "reserved_by": "owner", "reserved_on": "2026-12-02"}
    path.write_text(json.dumps({"video_sha256": sha, "spans": [span]}))
    return path


def test_exclusions_drop_rows_inside_the_span_and_margin(tmp_path, capsys):
    staged = _ready(tmp_path)
    _register(config=_bench(tmp_path))
    args = _args(tmp_path, staged, "--exclusions", str(_exclusions(tmp_path)),
                 "--context-margin-seconds", "0.15")
    assert export.main(args) == 0
    pts = [round(r.pts, 3) for r in dataset.read_labels(tmp_path / "out" / "labels.csv")]
    assert pts == [5.0, 5.5, 5.6, 5.7, 5.8, 5.9]  # 5.1 .. 5.4 dropped: [5.05, 5.45]
    data = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert data["exclusions"]["rows_dropped"] == 4
    assert data["exclusions"]["context_margin_seconds"] == 0.15
    assert "4 row(s) dropped" in capsys.readouterr().out


def test_exclusions_fail_closed(tmp_path, capsys):
    staged = _ready(tmp_path)
    _register(config=_bench(tmp_path))
    before = _manifest_bytes(tmp_path)
    wrong = _exclusions(tmp_path, sha="e" * 64)
    args = _args(tmp_path, staged, "--exclusions", str(wrong), "--context-margin-seconds", "1")
    assert export.main(args) == 2
    assert "not this one" in capsys.readouterr().err
    backwards = _exclusions(tmp_path, start=6.0, end=5.0)
    args = _args(tmp_path, staged, "--exclusions", str(backwards),
                 "--context-margin-seconds", "1")
    assert export.main(args) == 2
    assert "starts after it ends" in capsys.readouterr().err
    assert export.main(_args(tmp_path, staged, "--exclusions", str(backwards))) == 2
    assert "go together" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert _manifest_bytes(tmp_path) == before


def test_exclusions_never_unlock_a_test_match(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "test", "m")
    args = _args(tmp_path, staged, "--exclusions", str(_exclusions(tmp_path, end=99.0)),
                 "--context-margin-seconds", "0")
    assert export.main(args) == 2
    assert "test split" in capsys.readouterr().err


# -- the guard fails closed --------------------------------------------------


def _manifest_bytes(tmp_path):
    path = benchmark.manifest_path(_bench(tmp_path))
    return path.read_bytes() if path.exists() else None


def test_no_labels_dir_and_no_manifest_refuses_and_writes_nothing(tmp_path, capsys):
    staged = _ready(tmp_path)
    out = tmp_path / "out"
    assert export.main([str(staged), str(out), "--frames", "none"]) == 2
    err = capsys.readouterr().err
    assert "No split manifest" in err and "register_split.py" in err
    assert not out.exists()
    # conftest points LOCALAPPDATA here: the default folder was not created either.
    assert not benchmark.manifest_path(benchmark.BenchmarkConfig()).exists()


def test_an_unregistered_match_is_refused_and_never_recorded(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "e" * 64, "test", "another match")
    before = _manifest_bytes(tmp_path)
    for split in ("train", "val", "test"):
        assert export.main(_args(tmp_path, staged, "--split", split)) == 2
        err = capsys.readouterr().err
        assert "not in the split manifest" in err and f"--split {split}" in err
    assert not (tmp_path / "out").exists()
    assert _manifest_bytes(tmp_path) == before


def test_a_registered_train_match_exports_without_touching_the_manifest(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "train", "m")
    before = _manifest_bytes(tmp_path)
    assert export.main(_args(tmp_path, staged)) == 0
    assert _manifest_bytes(tmp_path) == before
    data = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert data["split_manifest"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert data["split_manifest"]["was_recorded"] is True


def test_no_checksum_and_no_video_is_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    record = review.load_pending(staged)
    record.tracking["video"]["checksum"] = None
    review.save_pending(record, tmp_path)
    bench = _bench(tmp_path)
    benchmark.register_video(bench, "d" * 64, "train", "m")
    manifest = benchmark.read_manifest(bench)
    manifest["matches"]["2026-08-21_Opp"] = {"split": "train", "match": "2026-08-21_Opp"}
    benchmark.manifest_path(bench).write_text(json.dumps(manifest))
    assert export.main(_args(tmp_path, staged)) == 2
    assert "no SHA-256" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_human_labels_of_another_recording_are_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "train", "m")
    labels = _human_labels(tmp_path, "train")
    data = json.loads(labels.read_text())
    data["match"]["video"] = {"sha256": "e" * 64}
    labels.write_text(json.dumps(data))
    assert export.main(_args(tmp_path, staged, "--human-labels", str(labels))) == 2
    assert "another recording" in capsys.readouterr().err
    data["match"]["video"] = {}
    labels.write_text(json.dumps(data))
    assert export.main(_args(tmp_path, staged, "--human-labels", str(labels),
                             "--tracknet-csv")) == 2
    assert "does not say which recording" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_video_override_must_be_the_recorded_video(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "train", "m")
    other = tmp_path / "other.mp4"
    other.write_bytes(b"a different recording")
    args = [str(staged), str(tmp_path / "out"), "--labels-dir", str(tmp_path / "bench"),
            "--video", str(other)]
    assert export.main(args) == 2
    assert "not the recording" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    # The same file passes once it is the recording the record names.
    record = review.load_pending(staged)
    record.tracking["video"]["checksum"] = video_stage.file_checksum(other)
    review.save_pending(record, tmp_path)
    benchmark.register_video(_bench(tmp_path), record.tracking["video"]["checksum"], "train", "o")
    assert export.main([*args, "--frames", "none"]) == 0
    assert export.main(args, reader=lambda *_: iter(())) == 0


def test_corrections_from_another_recordings_export_are_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "train", "m")
    folder = tmp_path / "old_export"
    folder.mkdir()
    fixed = folder / "labels.csv"
    dataset.write_labels(
        fixed,
        [dataset.LabelRow("p0003", 50, 5.0, "frames/p0003/0000050.jpg", 1, 1.0, 2.0,
                          dataset.HUMAN, None, 3, True, "train")],
    )
    (folder / "manifest.json").write_text(json.dumps({"video": {"sha256": "e" * 64}}))
    assert export.main(_args(tmp_path, staged, "--corrections", str(fixed))) == 2
    assert "another recording" in capsys.readouterr().err
    (folder / "manifest.json").write_text("{not json")
    assert export.main(_args(tmp_path, staged, "--corrections", str(fixed))) == 2
    assert "could not be read" in capsys.readouterr().err
    (folder / "manifest.json").write_text(
        json.dumps({"video": {"sha256": "d" * 64}, "split": "test"})
    )
    assert export.main(_args(tmp_path, staged, "--corrections", str(fixed))) == 2
    assert "from a test export" in capsys.readouterr().err
    (folder / "manifest.json").write_text(
        json.dumps({"video": {"sha256": "d" * 64}, "split": "train"})
    )
    assert export.main(_args(tmp_path, staged, "--corrections", str(fixed))) == 0


def test_corrections_with_no_export_manifest_beside_them_are_refused(tmp_path, capsys):
    staged = _ready(tmp_path)
    benchmark.register_video(_bench(tmp_path), "d" * 64, "train", "m")
    loose = tmp_path / "loose.csv"
    dataset.write_labels(
        loose,
        [dataset.LabelRow("p0003", 50, 5.0, "frames/p0003/0000050.jpg", 1, 1.0, 2.0,
                          dataset.HUMAN, None, 3, True, "train")],
    )
    before = _manifest_bytes(tmp_path)
    assert export.main(_args(tmp_path, staged, "--corrections", str(loose))) == 2
    assert "No manifest.json beside the corrections" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert _manifest_bytes(tmp_path) == before


def test_human_labels_are_split_by_the_manifest_not_their_own_field(tmp_path, capsys):
    staged = _ready(tmp_path)
    bench = _bench(tmp_path)
    benchmark.register_video(bench, "d" * 64, "train", "m")
    benchmark.register_video(bench, "e" * 64, "test", "part 2")
    labels = _human_labels(tmp_path, "train")
    data = json.loads(labels.read_text())
    record = review.load_pending(staged)
    # A file whose own split says train but whose recording is a test one.
    data["match"]["video"] = {"sha256": "e" * 64}
    with pytest.raises(benchmark.LabelFileError, match="held out for testing"):
        benchmark.check_label_file_split(bench, data, "train")
    # The exporter's final check reads it from the manifest too.
    with pytest.raises(benchmark.LabelFileError):
        export.check_final_rows(bench, record, [], "train", checksum="d" * 64, human=data)
    assert export.main(_args(tmp_path, staged, "--human-labels", str(labels))) == 0
    capsys.readouterr()
