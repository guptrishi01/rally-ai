"""Tests for the replay_events CLI, on a real-rules run of a scripted video.

Nothing decodes real footage or loads a model: the run is
`tests/tracking/test_replay.py`'s scripted rallies, tracked once per module.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import replay_events, track_match
from tests.tracking.conftest import exact_calibration, make_camera
from tests.tracking.test_replay import make_tracker, track
from tracking import pipeline as tp
from tracking.config import BallConfig, TrackerConfig
from tracking.events import AudioOnsets


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A tracked work folder with sidecars and timing files."""
    camera = make_camera()
    tmp_path = tmp_path_factory.mktemp("replay-cli")
    pipeline, _ = make_tracker(camera, exact_calibration(camera), tmp_path)
    return SimpleNamespace(folder=track(pipeline, tmp_path), pipeline=pipeline)


def test_an_unchanged_replay_is_identical_and_exits_0(run, capsys):
    assert replay_events.main([str(run.folder)]) == 0
    out = capsys.readouterr().out
    assert out.count("settings changed since tracking: none") == 3
    assert "every chunk identical" in out
    totals = json.loads(out.strip().splitlines()[-1])
    assert totals["identical"] is True and totals["chunks"] == [0, 1, 2]
    assert totals["totals"]["hits"][0] == totals["totals"]["hits"][1] > 0


def test_one_chunk_can_be_replayed_alone(run, capsys):
    assert replay_events.main([str(run.folder), "--chunk", "1"]) == 0
    out = capsys.readouterr().out
    assert "Chunk 1 (10-20s)" in out and "Chunk 0" not in out


def test_a_settings_change_that_alters_events_exits_1_and_says_where(run, monkeypatch, capsys):
    # A speed limit no ball meets: nothing links, so nothing is found.
    monkeypatch.setattr(
        replay_events, "TrackerConfig", lambda: TrackerConfig(ball=BallConfig(max_speed_mps=0.5))
    )
    assert replay_events.main([str(run.folder), "--chunk", "0"]) == 1
    out = capsys.readouterr().out
    assert "settings changed since tracking: ball" in out
    assert "differs" in out and "only in checkpoint at" in out
    assert "some chunks differ" in out


def test_audio_can_be_read_again_from_the_recording(run, monkeypatch, capsys):
    asked = []

    def reader(video, start, end, config):
        """Stands in for ffmpeg."""
        asked.append((str(video), start, end))
        return AudioOnsets(np.zeros(0), np.zeros(0))

    monkeypatch.setattr(replay_events.events_stage, "read_audio_onsets", reader)
    status = replay_events.main([str(run.folder), "--chunk", "1", "--reread-audio", "m.mp4"])
    assert status in (0, 1)
    assert asked == [("m.mp4", pytest.approx(7.0), pytest.approx(23.0))]
    assert "audio reread" in capsys.readouterr().out


def test_the_timing_records_are_printed(run, capsys):
    assert replay_events.main([str(run.folder), "--timing"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Timing: 3 chunk(s), 0.5 video min")
    assert "  chunk 0:" in out and "linking" in out and "checkpoint_save" in out


def test_problems_exit_2(run, tmp_path, capsys):
    assert replay_events.main([str(tmp_path / "missing")]) == 2
    assert replay_events.main([str(tmp_path)]) == 2
    assert "no candidate sidecars" in capsys.readouterr().err
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(run.folder, copy)
    store = tp.CheckpointStore(copy)
    store.write_manifest({**store.read_manifest(), "fingerprint": "f" * 16})
    assert replay_events.main([str(copy)]) == 2
    assert "does not belong to this run" in capsys.readouterr().err


def test_track_match_prints_the_runs_timing_line(tmp_path, monkeypatch, capsys):
    from tests.scripts.test_track_match import BASE, FakePipeline

    video = tmp_path / "match.mp4"
    video.write_bytes(b"not really a video")
    pipeline = FakePipeline(tmp_path / "pending")
    pipeline.last_timing = {
        "chunks": 2,
        "video_seconds": 300.0,
        "total": {"wall": 600.0, "cpu": 900.0},
        "seconds_per_video_minute": {"wall": 120.0, "cpu": 180.0},
        "stages": {"decode": {"wall": 100.0}, "ball_detector": {"wall": 400.0}},
        "peak_rss_bytes": 750 * 2**20,
    }
    monkeypatch.setattr(track_match, "build_pipeline", lambda args: pipeline)
    assert track_match.main([str(video), *BASE, "--date", "2026-08-21"]) == 0
    out = capsys.readouterr().out
    assert (
        "Timing: 2 chunk(s), 5.0 video min in 600s wall / 900s CPU (120.0 s per video minute): "
        "decode 100s, ball_detector 400s; peak RSS 750 MB." in out
    )
