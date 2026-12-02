"""Tests for the register_split CLI. Tiny synthetic files, temporary manifests only."""

from __future__ import annotations

import hashlib
import json

from scripts import register_split
from tracking import benchmark
from tracking import video as video_stage
from tracking.config import VideoConfig


def _video(tmp_path, content=b"not really a video, but bytes all the same"):
    path = tmp_path / "match.mp4"
    path.write_bytes(content)
    return path


def _run(tmp_path, video, *extra):
    return register_split.main(
        [str(video), "--labels-dir", str(tmp_path / "bench"), *extra]
    )


def test_the_checksum_is_the_trackers_own(tmp_path):
    content = bytes(range(256)) * 100
    video = _video(tmp_path, content)
    expected = hashlib.sha256(content).hexdigest()
    # Streamed in chunks smaller than the file, it is still the whole file's hash.
    assert video_stage.file_checksum(video, VideoConfig(checksum_chunk_bytes=1000)) == expected
    assert _run(tmp_path, video, "--split", "test", "--name", "m2") == 0
    manifest = benchmark.read_manifest(benchmark.BenchmarkConfig(labels_dir=tmp_path / "bench"))
    assert list(manifest["matches"]) == [video_stage.file_checksum(video)] == [expected]


def test_registering_writes_once_and_is_idempotent(tmp_path, capsys):
    video = _video(tmp_path)
    assert _run(tmp_path, video, "--split", "test", "--name", "2026-12-02 match") == 0
    out = capsys.readouterr().out
    sha = video_stage.file_checksum(video)
    assert f"sha256: {sha}" in out and "Recorded as test" in out
    path = tmp_path / "bench" / "splits.json"
    first = path.read_text(encoding="utf-8")
    entry = json.loads(first)["matches"][sha]
    assert entry["split"] == "test" and entry["match"] == "2026-12-02 match"
    assert entry["registered"]["video_name"] == "match.mp4"
    assert _run(tmp_path, video, "--split", "test", "--name", "other name") == 0
    assert "Already recorded as test" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == first


def test_a_different_split_is_refused(tmp_path, capsys):
    video = _video(tmp_path)
    assert _run(tmp_path, video, "--split", "test", "--name", "m") == 0
    capsys.readouterr()
    assert _run(tmp_path, video, "--split", "train", "--name", "m") == 2
    assert "already in the test split" in capsys.readouterr().err


def test_a_dry_run_writes_nothing(tmp_path, capsys):
    video = _video(tmp_path)
    assert _run(tmp_path, video, "--split", "val", "--name", "m", "--dry-run") == 0
    out = capsys.readouterr().out
    assert video_stage.file_checksum(video) in out and '"split": "val"' in out
    assert "Dry run: nothing written" in out
    assert not (tmp_path / "bench").exists()


def test_a_missing_video_is_a_clear_error(tmp_path, capsys):
    assert _run(tmp_path, tmp_path / "nope.mp4", "--split", "test", "--name", "m") == 2
    assert "no such video file" in capsys.readouterr().err


def test_the_default_manifest_is_the_per_user_one(tmp_path, capsys):
    # conftest points LOCALAPPDATA at a temporary folder.
    video = _video(tmp_path)
    assert register_split.main([str(video), "--split", "train", "--name", "m"]) == 0
    assert (tmp_path / "localappdata" / "rally-ai" / "benchmark" / "splits.json").exists()


def test_a_registered_recording_is_found_once_tracked(tmp_path):
    video = _video(tmp_path)
    assert _run(tmp_path, video, "--split", "test", "--name", "m") == 0
    config = benchmark.BenchmarkConfig(labels_dir=tmp_path / "bench")

    class Record:
        pending_name = "2026-12-02_Opp.json"
        tracking = {"video": {"checksum": video_stage.file_checksum(video)}}

    assert benchmark.assign_split(config, Record()) == "test"
    assert benchmark.assign_split(config, Record(), "test") == "test"
