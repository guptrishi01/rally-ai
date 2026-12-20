"""The practice overlay CLI: arguments, the output-folder rule, exit codes, the manifest line."""

from __future__ import annotations

from pathlib import Path

import pytest

from outputs import media
from outputs import practice_overlay as po
from scripts import render_practice
from tests.outputs.practice_fixtures import FakePose, FrameSource, Recorder, build_session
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
def fake_render(monkeypatch):
    """The real renderer with ffmpeg, frames, encoder and pose model replaced."""
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    monkeypatch.setattr(media, "settings_for", lambda *a, **k: po.media.EncodeSettings(
        "h264", "libx264", (), "mpegts"))  # fmt: skip
    monkeypatch.setattr(
        media, "concat", lambda parts, out, codec, runner=None: out.write_bytes(b"joined")
    )
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: [])
    real = po.render_practice_overlay
    calls = []

    def render(*args, **kwargs):
        calls.append((args, kwargs))
        kwargs.update(frame_source=FrameSource(), encoder_factory=Recorder)
        return real(*args, pose_estimator=FakePose(), **kwargs)

    monkeypatch.setattr(render_practice, "render_practice_overlay", render)
    return calls


def test_renders_and_prints_progress_and_the_manifest(tmp_path, files, fake_render, capsys):
    session, video = files
    out = tmp_path / "clips" / "wall.mp4"
    code = render_practice.main(
        [str(session), str(video), "--out", str(out), "--start", "0:02", "--end", "3",
         "--pose-stride", "3", "--height", "360", "--all"]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 0
    lines = printed.splitlines()
    assert lines[0].startswith("[planning 0%]")
    assert any(line.startswith("[rendering ") for line in lines)
    assert any(line.startswith("[done 100%]") for line in lines)
    assert lines[-1] == f"Manifest: {out.with_suffix('.json')}"
    assert out.with_suffix(".json").is_file()
    assert "note: Ball speed is not measured" in printed
    config = fake_render[0][0][3]
    assert (config.start, config.end, config.pose_stride, config.output_height) == (2, 3, 3, 360)
    assert config.rallies_only is False
    assert fake_render[0][1]["session_name"] == session.name


def test_bad_output_decode_returns_one(tmp_path, files, fake_render, monkeypatch, capsys):
    session, video = files
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: ["corrupt frame"])
    out = tmp_path / "wall.mp4"
    assert render_practice.main([str(session), str(video), "--out", str(out)]) == 1
    assert "DECODE ERRORS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        (models.WeightsMissingError("yolo11n-pose.pt missing"), "pose model could not be loaded"),
        (media.MediaError("no video stream"), "video could not be read"),
        (po.PracticeOverlayError("This session has no hits"), "no hits"),
    ],
)
def test_failures_exit_two_with_one_sentence(
    tmp_path, files, monkeypatch, capsys, problem, message
):
    session, video = files

    def fail(*_args, **_kwargs):
        raise problem

    monkeypatch.setattr(render_practice, "render_practice_overlay", fail)
    assert render_practice.main([str(session), str(video), "--out", str(tmp_path / "o.mp4")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and len(err.strip().splitlines()) == 1


def test_missing_video_bad_session_and_bad_settings(tmp_path, files, capsys):
    session, video = files
    out = str(tmp_path / "o.mp4")
    assert render_practice.main([str(session), str(tmp_path / "none.mp4"), "--out", out]) == 2
    assert "no such video" in capsys.readouterr().err
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    assert render_practice.main([str(other), str(video), "--out", out]) == 2
    assert "not a staged practice session" in capsys.readouterr().err
    assert render_practice.main(
        [str(session), str(video), "--out", out, "--start", "5", "--longest-rallies", "2"]
    ) == 2
    assert "not both" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        render_practice.main([str(session), str(video), "--start", "soon"])


def test_footage_never_goes_into_the_repository(tmp_path, files, capsys):
    session, video = files
    root = render_practice._REPO_ROOT
    inside = root / "src" / "wall.mp4"
    assert render_practice.main([str(session), str(video), "--out", str(inside)]) == 2
    assert "outside the repository" in capsys.readouterr().err
    assert not inside.exists()
    assert render_practice.output_allowed(tmp_path / "x.mp4", root)
    assert render_practice.output_allowed(root / "data" / "media" / "practice" / "x.mp4", root)
    assert not render_practice.output_allowed(root / "data" / "x.mp4", root)
    assert not render_practice.output_allowed(root, root)


def test_the_default_output_is_the_git_ignored_practice_folder(files):
    session, _video = files
    out = render_practice.default_out(session)
    assert out == render_practice.DEFAULT_FOLDER / "wall_0.0-10.0.mp4"
    assert render_practice.output_allowed(out)
    assert render_practice.default_out(Path("plain.json")).name == "plain.mp4"


def test_the_default_output_is_used_when_out_is_not_given(files, monkeypatch, capsys):
    session, video = files
    seen = {}

    def render(session_data, video_path, out, config, **kwargs):
        seen["out"] = out
        raise po.PracticeOverlayError("stop here")

    monkeypatch.setattr(render_practice, "render_practice_overlay", render)
    assert render_practice.main([str(session), str(video)]) == 2
    assert seen["out"] == render_practice.default_out(session)
