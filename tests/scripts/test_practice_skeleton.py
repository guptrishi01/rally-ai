"""The skeleton CLI for footage review: arguments, the output rule, exit codes, the file."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from outputs import media
from outputs import practice_review as pr
from scripts import practice_skeleton
from tests.outputs.practice_fixtures import PROCESSED, FakePose, FrameSource, build_session
from tracking import models
from tracking.practice.session import write_session

INFO = media.MediaInfo(Path("wall.mp4"), 10.0, 640, 360, "h264", 30.0, 0.0, "aac", 48000, "mono")


@pytest.fixture
def files(tmp_path):
    session = write_session(tmp_path / "wall_0.0-10.0.practice.json", build_session())
    video = tmp_path / "wall.mp4"
    video.write_bytes(b"not decoded: frames are injected")
    return session, video


@pytest.fixture
def fakes(monkeypatch):
    """No ffmpeg, no pose model: synthetic frames and a stick-figure estimator."""
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    asked = {}

    def frames(video, start, end, width, every):
        asked.setdefault("calls", []).append((start, end, width, every))
        return FrameSource(fps=30.0, size=PROCESSED)(video, start, end, width)

    monkeypatch.setattr(practice_skeleton, "default_frames", frames)
    monkeypatch.setattr(practice_skeleton, "load_pose_estimator", lambda: FakePose())
    return asked


def test_computes_the_skeleton_and_prints_progress(tmp_path, files, fakes, capsys):
    session, video = files
    out = tmp_path / "review" / "skeleton.npz"
    code = practice_skeleton.main(
        [str(session), str(video), "--out", str(out), "--scope", "all", "--pose-hz", "10"]
    )
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert any(line.startswith("[pose ") for line in printed.splitlines())
    assert printed.splitlines()[-1].startswith("[done 100%]")
    track = pr.load_pose_track(out)
    assert track.scope == "all" and track.pose_hz == 10.0
    assert track.found > 0
    assert fakes["calls"] == [(0.0, 10.0, PROCESSED[0], 3)]


def test_defaults_to_rallies_beside_the_session(tmp_path, files, fakes):
    session, video = files
    assert practice_skeleton.main([str(session), str(video)]) == 0
    out = practice_skeleton.default_out(session)
    assert out == session.with_name("wall_0.0-10.0.skeleton.npz")
    assert pr.load_pose_track(out).scope == "rallies"
    assert [c[:2] for c in fakes["calls"]] == [(1.0, 5.0), (6.0, 8.5)]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("no_video", "no such video"),
        ("inside_repo", "outside the repository"),
        ("wrong_video", "not the tracked recording"),
        ("no_model", "pose model could not be loaded"),
        ("bad_video", "could not be read"),
        ("no_tracks", "per-frame tracks"),
        ("not_a_session", "not a staged practice session"),
    ],
)
def test_refusals_exit_two_with_one_line(tmp_path, files, fakes, monkeypatch, capsys, problem,
                                         message):  # fmt: skip
    session, video = files
    out = tmp_path / "skeleton.npz"
    if problem == "no_video":
        video = tmp_path / "missing.mp4"
    elif problem == "inside_repo":
        out = Path(practice_skeleton.__file__).resolve().parents[1] / "skeleton.npz"
    elif problem == "wrong_video":
        wrong = dataclasses.replace(INFO, width=1920, height=1080)
        monkeypatch.setattr(media, "probe", lambda path, runner=None: wrong)
    elif problem == "no_model":

        def missing():
            raise models.ModelError("no pose weights")

        monkeypatch.setattr(practice_skeleton, "load_pose_estimator", missing)
    elif problem == "bad_video":

        def unreadable(path, runner=None):
            raise media.MediaError("moov atom not found")

        monkeypatch.setattr(media, "probe", unreadable)
    elif problem == "no_tracks":
        data = build_session()
        del data["tracks"]
        write_session(session, data)
    elif problem == "not_a_session":
        session.write_text('{"kind": "match"}', encoding="utf-8")
    code = practice_skeleton.main([str(session), str(video), "--out", str(out)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("error: ") and message in err
    assert not out.exists()


def test_data_media_inside_the_repo_is_allowed():
    root = Path(practice_skeleton.__file__).resolve().parents[1]
    assert practice_skeleton.output_allowed(root / "data" / "media" / "practice" / "s.npz")
    assert not practice_skeleton.output_allowed(root / "data" / "s.npz")


def test_the_default_frame_reader_strides_in_the_decoder(monkeypatch):
    seen = {}

    def iter_frames(path, start=None, end=None, stride=1, width=None, **_):
        seen.update(path=path, start=start, end=end, stride=stride, width=width)
        return iter(())

    from tracking import video as video_stage

    monkeypatch.setattr(video_stage, "iter_frames", iter_frames)
    list(practice_skeleton.default_frames("v.mp4", 1.0, 2.0, 1280, 4))
    assert seen == {"path": "v.mp4", "start": 1.0, "end": 2.0, "stride": 4, "width": 1280}
