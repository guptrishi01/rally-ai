"""The practice skeleton overlay: planning, provenance drawing, pose economy, the render."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from outputs import media
from outputs import practice_overlay as po
from outputs.media import EncodeSettings, MediaInfo
from tests.outputs.practice_fixtures import (
    BOX,
    PROCESSED,
    SOURCE,
    FakePose,
    FrameSource,
    Recorder,
    build_session,
)

INFO = MediaInfo(Path("wall.mp4"), 10.0, 640, 360, "h264", 30.0, 0.0, "aac", 48000, "mono")
SETTINGS = EncodeSettings("h264", "libx264", ("-crf", "23"), "mpegts")


@pytest.fixture
def session():
    return build_session()


@pytest.fixture
def view(session):
    return po.SessionView(session, SOURCE)


@pytest.fixture
def no_ffmpeg(monkeypatch):
    """Every ffmpeg step replaced; the joined output is a few bytes."""
    joined = []

    def concat(parts, out, codec, runner=None):
        joined.append((list(parts), codec))
        out.write_bytes(b"joined")

    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    monkeypatch.setattr(media, "settings_for", lambda *a, **k: SETTINGS)
    monkeypatch.setattr(media, "concat", concat)
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: [])
    Recorder.made = []
    return joined


def _render(tmp_path, session, config=None, pose=None, source=None, **extra):
    return po.render_practice_overlay(
        session,
        tmp_path / "wall.mp4",
        tmp_path / "out" / "overlay.mp4",
        config or po.PracticeOverlayConfig(),
        pose_estimator=pose or FakePose(),
        frame_source=source or FrameSource(),
        encoder_factory=Recorder,
        **extra,
    )


# --------------------------------------------------------------------------
# Settings, sizes, plans
# --------------------------------------------------------------------------


def test_config_refuses_impossible_settings():
    with pytest.raises(ValueError, match="not both"):
        po.PracticeOverlayConfig(start=1.0, longest_rallies=2)
    with pytest.raises(ValueError, match="longest_rallies"):
        po.PracticeOverlayConfig(longest_rallies=0)
    with pytest.raises(ValueError, match="pose_stride"):
        po.PracticeOverlayConfig(pose_stride=0)
    with pytest.raises(ValueError, match="output_height"):
        po.PracticeOverlayConfig(output_height=8)
    with pytest.raises(ValueError, match="output_fps"):
        po.PracticeOverlayConfig(output_fps=0)
    with pytest.raises(ValueError, match="end must be after"):
        po.PracticeOverlayConfig(start=5.0, end=5.0)


def test_progress_lines_match_track_practice():
    line = po.format_progress(po.PracticeRenderProgress("rendering", 0.426, "frame 3 of 7"))
    assert line == "[rendering 43%] frame 3 of 7"
    assert po.format_progress(po.PracticeRenderProgress("done", 1.0)) == "[done 100%]"


def test_output_size_never_upscales():
    assert po.output_size(640, 360, 720) == (640, 360)
    assert po.output_size(1921, 1081, 2000) == (1920, 1080)
    assert po.output_size(1920, 1080, 720) == (1280, 720)
    assert po.output_size(1080, 1920, 720) == (404, 718)


def test_plan_renders_rallies_with_a_pad_and_a_title(session):
    split = po.PracticeOverlayConfig(merge_gap_seconds=0.5)
    plan = po.plan_segments(session, split, 10.0)
    assert [(s.start, s.end, s.rallies) for s in plan] == [(1.0, 5.0, (0,)), (6.0, 8.5, (1,))]
    assert plan[0].title == ("Rally 1", "3 hit(s)", "ended: ball lost")
    # Padded rallies a second apart are one stretch by default.
    merged = po.plan_segments(session, po.PracticeOverlayConfig(), 10.0)
    assert len(merged) == 1 and merged[0].rallies == (0, 1)
    assert merged[0].title == ("Rallies 1, 2", "4 hit(s)")
    bare = po.plan_segments(session, po.PracticeOverlayConfig(title_seconds=0.0), 10.0)
    assert all(s.title == () for s in bare)


def test_plan_longest_rallies_range_and_all(session):
    longest = po.plan_segments(session, po.PracticeOverlayConfig(longest_rallies=1), 10.0)
    assert [s.rallies for s in longest] == [(0,)]
    ranged = po.plan_segments(session, po.PracticeOverlayConfig(start=6.5, end=9.0), 10.0)
    assert [(s.start, s.end, s.rallies) for s in ranged] == [(6.5, 8.5, (1,))]
    whole = po.plan_segments(
        session, po.PracticeOverlayConfig(start=1.0, end=3.0, rallies_only=False), 10.0
    )
    assert [(s.start, s.end, s.rallies, s.title) for s in whole] == [(1.0, 3.0, (0,), ())]
    # A clamped duration: the video is shorter than the session says.
    clamped = po.plan_segments(session, po.PracticeOverlayConfig(rallies_only=False), 9.0)
    assert clamped[0].end == 9.0


def test_plan_refuses_an_empty_range_or_one_with_no_rally(session):
    with pytest.raises(po.PracticeOverlayError, match="Nothing to render"):
        po.plan_segments(session, po.PracticeOverlayConfig(start=20.0, end=30.0), 10.0)
    with pytest.raises(po.PracticeOverlayError, match="No rally"):
        po.plan_segments(session, po.PracticeOverlayConfig(start=5.0, end=6.0), 10.0)
    # A rally touching the range's very end with no pad leaves nothing to show.
    edge = po.plan_segments(
        session, po.PracticeOverlayConfig(start=4.5, end=7.0, pad_seconds=0.0), 10.0
    )
    assert edge == []


# --------------------------------------------------------------------------
# Skeletons: nothing invented
# --------------------------------------------------------------------------


def _pose(pts, shift=0.0, confidence=0.9):
    keypoints = np.tile([[10.0 + shift, 20.0]], (17, 1))
    sure = np.full(17, confidence)
    sure[3] = 0.1
    return po.PoseFrame(pts, keypoints, sure)


def test_a_measured_skeleton_keeps_only_sure_keypoints():
    assert po.measured_skeleton(None, 0.3) is None
    assert po.measured_skeleton(_pose(1.0, confidence=0.2), 0.3) is None
    skeleton = po.measured_skeleton(_pose(1.0), 0.3)
    assert skeleton.provenance == "measured"
    assert not skeleton.visible[3] and skeleton.visible.sum() == 16


def test_interpolation_never_bridges_what_it_should_not():
    a, b = _pose(1.0), _pose(1.1, shift=10.0)
    assert po.interpolated_skeleton(None, b, 1.05, 0.3, 0.25) is None
    assert po.interpolated_skeleton(a, None, 1.05, 0.3, 0.25) is None
    assert po.interpolated_skeleton(a, _pose(1.5), 1.2, 0.3, 0.25) is None  # too far apart
    assert po.interpolated_skeleton(a, _pose(1.1, confidence=0.1), 1.05, 0.3, 0.25) is None
    middle = po.interpolated_skeleton(a, b, 1.05, 0.3, 0.25)
    assert middle.provenance == "interpolated"
    assert middle.points[0][0] == pytest.approx(15.0)
    assert not middle.visible[3]  # unsure at either end: not drawn
    same = po.interpolated_skeleton(a, _pose(1.0, shift=4.0), 1.0, 0.3, 0.25)
    assert same.points[0][0] == pytest.approx(10.0)


def test_skeletons_are_drawn_solid_or_dashed():
    config = po.PracticeOverlayConfig()
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    points = np.stack([np.linspace(100, 300, 17), np.linspace(50, 300, 17)], axis=1)
    visible = np.ones(17, dtype=bool)
    points[7] = (600.0, 20.0)
    visible[7] = False  # the left elbow: not drawn, nor either left-arm limb
    solid = image.copy()
    po.draw_skeleton(solid, po.Skeleton(points, visible, "measured"), config)
    dashed = image.copy()
    po.draw_skeleton(dashed, po.Skeleton(points, visible, "interpolated"), config)
    assert solid.any() and dashed.any()
    assert (solid != 0).sum() > (dashed != 0).sum()  # dashes leave gaps
    elbow = tuple(int(v) for v in points[7])
    assert not solid[elbow[1], elbow[0]].any()
    assert po._limb_color(5, 7, config) == config.left_rgb
    assert po._limb_color(6, 8, config) == config.right_rgb
    assert po._limb_color(5, 6, config) == config.centre_rgb


# --------------------------------------------------------------------------
# The session, frame by frame
# --------------------------------------------------------------------------


def test_the_view_scales_and_follows_the_player(view):
    assert view.scale == (2.0, 2.0)
    assert view.box_at(2.0) == tuple(v * 2 for v in BOX)
    assert view.box_at(5.5) is None  # not tracked: no box, no skeleton
    assert view.box_at(-1.0) is None


def test_the_ball_trail_and_recent_hits(view):
    trail = view.ball_trail(2.0, 0.1)
    assert [round(t, 4) for t, _xy, _seen in trail] == [1.9, 1.9333, 1.9667, 2.0]
    assert trail[0][1] == (200.0, 160.0)
    assert [h["index"] for h in view.recent_hits(2.9, 1.0)] == [0, 1]
    assert view.recent_hits(5.0, 0.5) == []


def test_the_panel_counts_hits_sides_and_the_rally(view):
    assert view.panel_lines(1.0) == [
        "Hits so far: 0",
        "Forehand 0   Backhand 0   side not told 0",
        "Between rallies",
    ]
    assert view.panel_lines(3.7) == [
        "Hits so far: 3 (1 inferred)",
        "Forehand 1   Backhand 1   side not told 1",
        "Rally 1: 3 hit(s)",
    ]
    assert view.panel_lines(7.2)[2] == "Rally 2: 1 hit(s)"
    assert not any("mph" in line or "km/h" in line for line in view.panel_lines(9.0))


def test_strokes_are_shown_as_recorded():
    session = build_session()
    texts = [po._stroke_text(hit) for hit in session["hits"]]
    assert texts == ["Forehand", "Backhand", "stroke unknown", "Forehand (inferred)"]
    assert po._stroke_text({"stroke": None}) == "stroke unknown"
    assert po._side({"stroke": {"side": None}}) == "not told"


def test_legend_lines_say_what_is_drawn():
    skeleton = po.Skeleton(np.zeros((17, 2)), np.ones(17, dtype=bool), "measured")
    between = po.Skeleton(np.zeros((17, 2)), np.ones(17, dtype=bool), "interpolated")
    assert "pose found in this frame" in po.legend_lines(1.0, True, skeleton)[1]
    assert "ball: seen" in po.legend_lines(1.0, True, skeleton)[1]
    assert "between pose frames" in po.legend_lines(1.0, False, between)[1]
    assert "ball: bridged" in po.legend_lines(1.0, False, between)[1]
    line = po.legend_lines(12.5, None, None)
    assert "no pose at this frame" in line[1] and "not tracked" in line[1]
    assert "12.500" in line[2]


def test_compose_draws_on_a_copy(view):
    config = po.PracticeOverlayConfig()
    image = np.full((360, 640, 3), 90, dtype=np.uint8)
    image.flags.writeable = False
    points = np.stack([np.linspace(280, 360, 17), np.linspace(120, 340, 17)], axis=1)
    skeleton = po.Skeleton(points, np.ones(17, dtype=bool), "measured")
    drawn = po.compose(image, 2.0, view, skeleton, config)
    assert (image == 90).all() and (drawn != 90).any()
    # A seen ball, a bridged one, none at all; a hit with no position.
    assert po.draw_ball(drawn.copy(), view, round(1.9 + 2 / 30, 4), config) is True
    assert po.draw_ball(drawn.copy(), view, 2.0, config) is False
    assert po.draw_ball(drawn.copy(), view, 6.0, config) is None
    before = drawn.copy()
    po.draw_hits(drawn, view, 3.7, config)  # hit 2 has no image position
    po.draw_hits(drawn, view, 2.85, config)  # hit 1 interpolated, hit 0 measured
    assert (drawn != before).any()


def test_hit_labels_mark_inferred_hits():
    session = build_session()
    session["hits"][0]["provenance"] = "inferred"
    view = po.SessionView(session, SOURCE)
    image = np.full((360, 640, 3), 90, dtype=np.uint8)
    po.draw_hits(image, view, 2.1, po.PracticeOverlayConfig())
    assert (image != 90).any()


def test_a_view_with_no_ball_track(session):
    session["tracks"]["ball"] = {"source": "x", "pts": [], "xy": [], "measured": []}
    view = po.SessionView(session, SOURCE)
    assert view.ball_trail(2.0, 0.5) == []


# --------------------------------------------------------------------------
# The render
# --------------------------------------------------------------------------


def test_render_runs_pose_on_every_other_rendered_frame_only(tmp_path, session, no_ffmpeg):
    pose = FakePose()
    said = []
    source = FrameSource()
    config = po.PracticeOverlayConfig(merge_gap_seconds=0.5)
    manifest = _render(
        tmp_path, session, config, pose=pose, source=source, progress=said.append
    )
    out = tmp_path / "out" / "overlay.mp4"
    assert out.read_bytes() == b"joined"
    written = json.loads(out.with_suffix(".json").read_text())
    assert written == manifest
    assert manifest["kind"] == "practice_overlay" and manifest["clock"] == "video_pts"
    assert manifest["resolution"] == "640x360" and manifest["source_video"] == "wall.mp4"
    # Two rallies, each after its title card: 4 parts joined, as H.264.
    parts, codec = no_ffmpeg[0]
    assert codec == "h264" and [p.name for p in parts] == [
        "001_title.ts",
        "001_overlay.ts",
        "002_title.ts",
        "002_overlay.ts",
    ]
    kinds = [s["kind"] for s in manifest["segments"]]
    assert kinds == ["title", "rallies", "title", "rallies"]
    overlay_frames = sum(s.get("frames", 0) for s in manifest["segments"])
    assert overlay_frames == round(4.0 * 30) + round(2.5 * 30)
    assert manifest["frames_written"] == overlay_frames
    # Decoded at the output width; pose on half the frames, only where the
    # player was tracked (4.4-6.0 s has no box), on the output-sized frame.
    assert {width for _s, _e, width in source.asked} == {640}
    stats = manifest["pose"]
    assert stats["model"] == "fake-pose@1" and stats["stride"] == 2
    assert stats["runs"] == len(pose.calls) and stats["found"] == stats["runs"]
    assert stats["runs"] + stats["no_player_box"] == pytest.approx(overlay_frames / 2, abs=3)
    assert all(shape == (360, 640, 3) for shape, _box in pose.calls)
    assert pose.calls[0][1] == tuple(v * 2 for v in BOX)
    assert stats["frames_with_measured_pose"] == stats["runs"]
    assert stats["frames_with_interpolated_pose"] > 0 and stats["frames_without_skeleton"] > 0
    assert manifest["counts"]["hits"] == 4 and manifest["counts"]["rallies"] == 2
    assert any("Ball speed is not measured" in note for note in manifest["notes"])
    assert manifest["seconds_per_frame"] is not None
    stages = [p.stage for p in said]
    assert stages[0] == "planning" and stages[-1] == "done"
    assert {"title", "rendering", "joining", "verifying"} <= set(stages)
    assert all(0.0 <= p.fraction <= 1.0 for p in said)
    # Every encoder got the recording's sound for its own stretch.
    overlays = [r for r in Recorder.made if "audio" in r.kwargs]
    assert [r.kwargs["audio"][1:3] for r in overlays] == [(1.0, 5.0), (6.0, 8.5)]
    assert all(r.closed for r in Recorder.made)
    # The work folder is gone.
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"overlay.mp4", "overlay.json"}


def test_a_stride_of_one_poses_every_frame_and_needs_no_interpolation(
    tmp_path, session, no_ffmpeg
):
    config = po.PracticeOverlayConfig(start=2.0, end=3.0, rallies_only=False, pose_stride=1)
    manifest = _render(tmp_path, session, config)
    stats = manifest["pose"]
    assert stats["frames_with_interpolated_pose"] == 0
    assert stats["runs"] == manifest["frames_written"] == 30
    assert [s["kind"] for s in manifest["segments"]] == ["range"]


def test_a_pose_frame_that_finds_nobody_is_not_bridged(tmp_path, session, no_ffmpeg):
    config = po.PracticeOverlayConfig(start=2.0, end=3.0, rallies_only=False, pose_stride=3)
    manifest = _render(tmp_path, session, config, pose=FakePose(none_every=2))
    stats = manifest["pose"]
    assert 0 < stats["found"] < stats["runs"]
    # Frames next to a pose frame that found nobody get no skeleton.
    assert stats["frames_without_skeleton"] >= stats["runs"] - stats["found"]


def test_a_source_slower_than_the_output_holds_frames(tmp_path, session, no_ffmpeg):
    config = po.PracticeOverlayConfig(start=2.0, end=3.0, rallies_only=False, output_fps=60.0)
    manifest = _render(tmp_path, session, config, source=FrameSource(fps=30.0, size=(320, 180)))
    assert manifest["frames_written"] == 60
    stats = manifest["pose"]
    drawn = (
        stats["frames_with_measured_pose"]
        + stats["frames_with_interpolated_pose"]
        + stats["frames_without_skeleton"]
    )
    assert drawn == 30  # distinct source frames, each drawn once and held


def test_notes_when_no_skeleton_could_be_drawn(tmp_path, session, no_ffmpeg):
    config = po.PracticeOverlayConfig(start=5.1, end=5.9, rallies_only=False)
    manifest = _render(tmp_path, session, config)
    assert manifest["pose"]["runs"] == 0
    assert any("not tracked in any rendered frame" in n for n in manifest["notes"])
    nobody = FakePose(confidence=0.9)
    nobody.none_every = 1
    config = po.PracticeOverlayConfig(start=2.0, end=2.5, rallies_only=False)
    manifest = _render(tmp_path, session, config, pose=nobody)
    assert any("found nobody" in n for n in manifest["notes"])


def test_a_tiny_player_box_is_not_posed(tmp_path, session, no_ffmpeg):
    config = po.PracticeOverlayConfig(start=2.0, end=2.5, rallies_only=False, min_box_height_px=500)
    pose = FakePose()
    manifest = _render(tmp_path, session, config, pose=pose)
    assert pose.calls == [] and manifest["pose"]["no_player_box"] > 0


def test_refusals(tmp_path, session, no_ffmpeg, monkeypatch):
    empty = dict(session, hits=[])
    with pytest.raises(po.PracticeOverlayError, match="no hits"):
        _render(tmp_path, empty)
    untracked = {k: v for k, v in session.items() if k != "tracks"}
    with pytest.raises(po.PracticeOverlayError, match="track_practice.py --force"):
        _render(tmp_path, untracked)
    other = dict(session, video=dict(session["video"], width=1920, height=1080, duration=99.0))
    with pytest.raises(po.PracticeOverlayError, match="not the tracked recording") as error:
        _render(tmp_path, other)
    assert "1920x1080" in str(error.value) and "99.0" in str(error.value)
    monkeypatch.setattr(media, "settings_for", lambda *a, **k: None)
    with pytest.raises(po.PracticeOverlayError, match="H.264"):
        _render(tmp_path, session)


def test_no_frames_in_a_stretch_aborts_the_encoder(tmp_path, session, no_ffmpeg):
    config = po.PracticeOverlayConfig(start=2.0, end=3.0, rallies_only=False)
    with pytest.raises(po.PracticeOverlayError, match="No video frames"):
        _render(tmp_path, session, config, source=FrameSource(empty=True))
    assert Recorder.made[-1].aborted
    assert [p.name for p in (tmp_path / "out").iterdir()] == []


def test_a_join_that_fails_part_way_leaves_no_overlay_and_no_manifest(
    tmp_path, session, no_ffmpeg, monkeypatch
):
    """The web app takes an overlay plus a fresh manifest as a finished render, so a
    half-written video must never sit under the output's own name."""

    def broken(parts, out, codec, runner=None):
        out.write_bytes(b"half an mp4")
        raise media.MediaError("ffmpeg was stopped")

    monkeypatch.setattr(media, "concat", broken)
    with pytest.raises(media.MediaError):
        _render(tmp_path, session)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == []


def test_the_overlay_appears_whole_and_its_manifest_last(tmp_path, session, no_ffmpeg, monkeypatch):
    seen = {}

    def join(parts, out, codec, runner=None):
        seen["joined_to"] = out
        out.write_bytes(b"joined")

    monkeypatch.setattr(media, "concat", join)
    _render(tmp_path, session)
    out = tmp_path / "out" / "overlay.mp4"
    assert seen["joined_to"] != out  # joined under another name, then moved into place
    assert sorted(p.name for p in out.parent.iterdir()) == ["overlay.json", "overlay.mp4"]
    assert out.read_bytes() == b"joined"
    assert out.with_suffix(".json").stat().st_mtime_ns >= out.stat().st_mtime_ns


@pytest.mark.parametrize(
    "calibration",
    [
        None,
        {"mode": "none", "plane": None, "attempts": []},
        {"mode": "court_auto", "plane": {"mode": "court_auto"}, "attempts": []},
        {"mode": "floor_marks", "plane": {"mode": "floor_marks"}, "attempts": []},
    ],
)
def test_the_manifest_states_positions_as_the_session_card_does(
    tmp_path, session, no_ffmpeg, calibration
):
    from tracking.practice.positions import positions_statement
    from webapp.practice import session_summary

    session = dict(session, calibration=calibration)
    manifest = _render(tmp_path, session)
    assert manifest["positions"] == session_summary(session)["positions"]
    assert manifest["positions"] == positions_statement(session)
    said = " ".join(manifest["notes"])
    assert "drawn on the picture" in said
    if calibration and calibration["plane"]:
        assert "Positions are image space" not in said
        assert manifest["positions"] in said
    else:
        assert "image space" in said


def test_a_portrait_recording_matches_its_rotated_session(tmp_path, session, no_ffmpeg):
    session["video"].update(width=360, height=640)
    assert po.check_video(session, INFO) == []
    assert po.check_video({"video": {}}, INFO) == []


def test_session_from_a_path_and_the_pinned_pose_model(tmp_path, session, no_ffmpeg, monkeypatch):
    from tracking import models
    from tracking.practice.session import write_session

    path = write_session(tmp_path / "wall_0.0-10.0.practice.json", session)

    class Model:
        def predict(self, crop, imgsz, verbose):  # pragma: no cover - never reached
            raise AssertionError

    loaded = SimpleNamespace(model=Model(), source="yolo11n-pose@test")
    monkeypatch.setattr(models, "load_pose_model", lambda config=None: loaded)
    estimator = po.load_pose_estimator()
    assert estimator.name == "yolo11n-pose@test"
    monkeypatch.setattr(po, "load_pose_estimator", lambda: FakePose())
    config = po.PracticeOverlayConfig(start=2.0, end=2.2, rallies_only=False)
    manifest = po.render_practice_overlay(
        path,
        tmp_path / "wall.mp4",
        tmp_path / "out" / "overlay.mp4",
        config,
        frame_source=FrameSource(),
        encoder_factory=Recorder,
    )
    assert manifest["staged_session"] == path.name
    assert manifest["pose"]["model"] == "fake-pose@1"


def test_a_missing_pose_model_fails_before_any_work(tmp_path, session, no_ffmpeg, monkeypatch):
    from tracking import models

    def missing(config=None):
        raise models.WeightsMissingError("yolo11n-pose.pt is not installed")

    monkeypatch.setattr(models, "load_pose_model", missing)
    with pytest.raises(models.ModelError, match="not installed"):
        po.render_practice_overlay(
            session, tmp_path / "wall.mp4", tmp_path / "out" / "o.mp4", encoder_factory=Recorder
        )
    assert Recorder.made == []


def test_default_frames_decode_at_the_output_width(monkeypatch):
    from tracking import video as video_stage

    asked = {}
    monkeypatch.setattr(
        video_stage, "iter_frames", lambda video, **kwargs: asked.update(kwargs) or iter(())
    )
    assert list(po._default_frames(Path("wall.mp4"), 1.0, 2.0, 640)) == []
    assert asked == {"start": 1.0, "end": 2.0, "width": 640}


# --------------------------------------------------------------------------
# For real: ffmpeg, a generated test pattern, a fake pose model
# --------------------------------------------------------------------------


def _ffmpeg_available() -> bool:
    try:
        return subprocess.run([media.ffmpeg_exe(), "-version"], capture_output=True).returncode == 0
    except (media.MediaError, OSError):
        return False


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not available")
def test_end_to_end_on_a_synthetic_video(tmp_path):
    video = tmp_path / "wall.mp4"
    subprocess.run(
        [
            media.ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000:d=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "1",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    session = build_session(duration=media.probe(video).duration)
    config = po.PracticeOverlayConfig(
        output_height=180, x264_preset="ultrafast", pad_seconds=0.3, merge_gap_seconds=0.5
    )
    manifest = po.render_practice_overlay(
        session, video, tmp_path / "overlay.mp4", config, pose_estimator=FakePose()
    )
    assert manifest["decode_errors"] == []
    assert manifest["resolution"] == "320x180"
    expected = 2 * config.title_seconds + (2.0 + 0.6) + (0.5 + 0.6)
    assert manifest["duration_seconds"] == pytest.approx(expected, abs=0.25)
    assert manifest["pose"]["runs"] > 0
    assert (tmp_path / "overlay.json").is_file()
    assert PROCESSED == (320, 180)


def test_the_ball_path_is_not_joined_across_a_gap(session):
    session["tracks"]["ball"] = {
        "source": "x",
        "pts": [2.0, 2.3],
        "xy": [[10.0, 10.0], [300.0, 170.0]],
        "measured": [True, True],
    }
    view = po.SessionView(session, SOURCE)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    assert po.draw_ball(image, view, 2.3, po.PracticeOverlayConfig()) is True
    assert not image[180, 310].any()  # half way along: no line drawn
