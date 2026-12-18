"""Tests for the practice front door: video in, staged session out.

No model, no footage, no ffmpeg: frames are drawn from a simulated session
(`practice_scenes.render_frames`) and handed to the **real** motion ball
detector and linker; people, sound and calibration are injected fakes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tracking import models
from tracking.calibrate import CalibrationResult
from tracking.events import AudioOnsets
from tracking.pipeline import ManualKeypoints
from tracking.players import PersonDetection
from tracking.practice import pipeline as pp
from tracking.practice import session as ps
from tracking.practice.config import PracticeConfig
from tracking.practice.events import PracticeEvent, Rally, SessionEvents
from tracking.practice.ground import FloorMark
from tracking.provenance import Provenance
from tracking.strokes import UNKNOWN, Pose
from tracking.video import PtsIndex, VideoInfo, VideoSource

from . import practice_scenes as S

WIDTH = 640
SCALE = WIDTH / S.SIZE[0]


class Session:
    """A simulated wall session served as a video file would be."""

    def __init__(self, pattern="FBFFB", hidden=()):
        self.scene = S.simulate(pattern)
        self.hidden = hidden
        self.reads = []

    def load(self, path):
        index = PtsIndex(self.scene.times)
        info = VideoInfo(
            path=Path(path),
            width=WIDTH,
            height=round(S.SIZE[1] * SCALE),
            rotation=0,
            codec="fake",
            nominal_fps=S.FPS,
            average_fps=S.FPS,
            duration=float(self.scene.times[-1]),
            start_time=0.0,
            frame_count=len(self.scene.times),
            is_vfr=False,
        )
        return VideoSource(info, index, index.stats(), None)

    def frames(self, _path, start, end, _index, width):
        self.reads.append((start, end, width))
        for frame in S.render_frames(self.scene, WIDTH, self.hidden):
            if start - 1e-9 <= frame.pts <= end + 1e-9:
                yield frame

    def audio(self, _path, start, end):
        heard = S.audio_for(self.scene)
        keep = (heard.times >= start) & (heard.times <= end)
        return AudioOnsets(heard.times[keep], heard.strengths[keep])


class Player:
    name = "fake-person"

    def detect(self, _image):
        box = tuple(float(v) * SCALE for v in S.player_box())
        return [PersonDetection(box, 0.9), PersonDetection((5.0, 5.0, 15.0, 30.0), 0.6)]


class FixedPose:
    name = "fake-pose"

    def __init__(self):
        self.calls = 0

    def estimate(self, _image, box):
        self.calls += 1
        keypoints = np.zeros((17, 2))
        keypoints[5], keypoints[6] = (box[0] + 10, box[1] + 40), (box[2] - 10, box[1] + 40)
        keypoints[9] = keypoints[10] = (box[2] + 30, box[1] + 100)
        return Pose(keypoints, np.full(17, 0.9))


def _stages(session, **extra):
    settings = dict(
        person_detector=Player(),
        use_pose=False,
        audio_reader=session.audio,
        frame_reader=session.frames,
        video_loader=session.load,
        try_automatic_calibration=False,
    )
    settings.update(extra)
    return pp.PracticeStages(**settings)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "wall session.mp4"
    path.write_bytes(b"not really a video")
    return path


def test_a_session_is_tracked_and_staged(tmp_path, video):
    session = Session("FBFFBFB")
    pipeline = pp.PracticePipeline(PracticeConfig(output_dir=tmp_path / "out"), _stages(session))
    said = []
    path = pipeline.run(video, progress=said.append)
    assert path.parent == tmp_path / "out" and path.name.endswith(".practice.json")
    data = json.loads(path.read_text())
    assert data["kind"] == "practice_session" and data["format"] == 1
    truth = session.scene
    times = [h["pts"] for h in data["hits"]]
    assert len(times) == len(truth.hits)
    assert max(abs(a - b) for a, b in zip(times, truth.hits)) < 0.03
    # Every hit was heard; the side follows the pattern.
    assert all("audio" in h["cues"] for h in data["hits"])
    sides = [(h["stroke"]["side"] or {}).get("value") for h in data["hits"]]
    told = [(s, t) for s, t in zip(sides, truth.sides) if s is not None]
    assert told and all(s == t for s, t in told)
    assert data["stats"]["rallies"] == 1 and data["stats"]["hits_per_rally"]["longest"] == 7
    assert data["stats"]["tempo_seconds"]["n"] == 6
    assert data["calibration"]["mode"] == "none"
    assert any("No floor calibration" in line for line in data["not_measured"])
    assert any("No pose model ran" in line for line in data["not_measured"])
    assert data["player"]["others_ignored"] > 0
    assert data["video"]["processed_size"] == [WIDTH, 360]
    assert data["audio"]["read"] and data["audio"]["onsets"] == 14
    assert data["ball"]["rally_coverage"] > 0.5
    assert all(h["position_m"] is None for h in data["hits"])
    assert said[0].stage == "opening" and said[-1].stage == "staged"
    tracking = [p for p in said if p.stage == "tracking"]
    assert tracking and 0 < tracking[0].fraction <= 1 and "tracked" in tracking[0].message
    # Already staged: not tracked again, unless forced.
    reads = len(session.reads)
    assert pipeline.run(video) == path and len(session.reads) == reads
    assert pipeline.run(video, force=True) == path and len(session.reads) > reads


def test_floor_marks_add_positions_and_pose_is_used(tmp_path, video):
    session = Session("FF")
    marks = []
    for x, distance in [(-1.0, 4.0), (1.0, 4.0), (1.0, 7.0), (-1.0, 7.0)]:
        pixel = S.project(np.array([x, S.WALL_Y - distance, 0.0]))[0] * SCALE
        marks.append(FloorMark((float(pixel[0]), float(pixel[1])), (x, distance)))
    pose = FixedPose()
    pipeline = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path), _stages(session, pose_estimator=pose)
    )
    data = json.loads(pipeline.run(video, floor_marks=(marks, None)).read_text())
    assert data["calibration"]["mode"] == "floor_marks"
    spots = [h["position_m"]["value"] for h in data["hits"]]
    # The player's feet: 0.3m along the wall, PLAYER_Y from the camera.
    assert all(abs(x - S.PLAYER_X) < 0.05 for x, _ in spots)
    assert all(abs(y - (S.WALL_Y - S.PLAYER_Y)) < 0.05 for _, y in spots)
    assert data["stats"]["position_m"]["n"] == len(spots)
    assert any(b["position_m"] for b in data["bounces"])
    assert pose.calls > 0 and data["models"]["pose"] == "fake-pose"
    assert any(h["stroke"]["pose_used"] for h in data["hits"])


def test_feet_out_of_frame_get_no_position(tmp_path, video):
    session = Session("FF")

    class Cut(Player):
        def detect(self, _image):
            return [PersonDetection((250.0, 100.0, 330.0, 360.0), 0.9)]

    marks = [FloorMark((0.0, 200.0), (0, 0)), FloorMark((600.0, 200.0), (3, 0)),
             FloorMark((600.0, 350.0), (3, 2)), FloorMark((0.0, 350.0), (0, 2))]
    pipeline = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path), _stages(session, person_detector=Cut())
    )
    data = json.loads(pipeline.run(video, floor_marks=(marks, None)).read_text())
    assert all(h["position_m"] is None for h in data["hits"])
    assert any("feet were cut off" in note for note in data["notes"])


def test_calibration_attempts_are_recorded(tmp_path, video, calibration):
    session = Session("FF")
    keypoints = ManualKeypoints({"near_baseline:left_singles": (1.0, 2.0)})
    pipeline = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path),
        _stages(
            session,
            try_automatic_calibration=True,
            calibrator=lambda _video, _at: CalibrationResult(None, "no court in view."),
        ),
    )
    data = json.loads(pipeline.run(video, keypoints=keypoints).read_text())
    attempts = data["calibration"]["attempts"]
    assert attempts[0].startswith("Court keypoints:")
    assert attempts[1] == "Automatic court calibration: abstained - no court in view."
    assert data["calibration"]["plane"] is None


def test_missing_models_fall_back_with_a_note(tmp_path, video, monkeypatch):
    def unavailable(_config):
        raise models.WeightsMissingError("weights not installed")

    monkeypatch.setattr(models, "load_person_model", unavailable)
    monkeypatch.setattr(models, "load_pose_model", unavailable)
    session = Session("FF")
    pipeline = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path),
        _stages(session, person_detector=None, use_pose=True),
    )
    data = json.loads(pipeline.run(video).read_text())
    assert data["models"]["person"] == "motion-person-v1" and data["models"]["pose"] is None
    assert any("motion detector" in note for note in data["notes"])
    assert any("No pose model could be loaded" in note for note in data["notes"])
    assert any("found in only" in note for note in data["notes"])


def test_learned_models_are_used_when_they_load(tmp_path, video, monkeypatch):
    class Loaded:
        model, source = object(), "yolo-fake@1"

    monkeypatch.setattr(models, "load_person_model", lambda _config: Loaded())
    monkeypatch.setattr(models, "load_pose_model", lambda _config: Loaded())
    pipeline = pp.PracticePipeline(PracticeConfig(output_dir=tmp_path), pp.PracticeStages())
    person, note = pipeline._person()
    pose, pose_note = pipeline._pose()
    assert person.name == "yolo-fake@1" and pose.name == "yolo-fake@1"
    assert note is None and pose_note is None


def test_bad_ranges_and_empty_videos(tmp_path, video):
    session = Session("FF")
    pipeline = pp.PracticePipeline(PracticeConfig(output_dir=tmp_path), _stages(session))
    with pytest.raises(ValueError, match="Nothing to track"):
        pipeline.run(video, start=50.0, end=40.0)

    def nothing(*_args):
        return iter(())

    empty = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path), _stages(session, frame_reader=nothing)
    )
    with pytest.raises(pp.PracticeError, match="No frame could be decoded"):
        empty.run(video, start=1.0, end=2.0)


def test_a_range_and_the_processing_width(tmp_path, video):
    session = Session("FFFF")
    config = PracticeConfig(output_dir=tmp_path, process_width=320)
    path = pp.PracticePipeline(config, _stages(session)).run(video, start=2.0, end=5.0)
    assert path.name.endswith("_2.0-5.0.practice.json")
    assert session.reads[0] == (2.0, 5.0, 320)


def test_the_real_readers_are_used_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pp.video_stage, "load_video", lambda *a, **k: calls.append("load"))
    monkeypatch.setattr(pp.video_stage, "iter_frames", lambda *a, **k: calls.append("frames"))
    monkeypatch.setattr(pp.events_stage, "read_audio_onsets", lambda *a: calls.append("audio"))
    monkeypatch.setattr(pp.calibrate, "calibrate_video", lambda *a: calls.append("calibrate"))
    pipeline = pp.PracticePipeline(PracticeConfig(output_dir=tmp_path), pp.PracticeStages())
    pipeline._load(Path("x"))
    pipeline._frames(Path("x"), 0.0, 1.0, None, None)
    pipeline._audio(Path("x"), 0.0, 1.0)
    pipeline._automatic(Path("x"), 1.0)
    assert calls == ["load", "frames", "audio", "calibrate"]


def test_default_output_folder_is_outside_the_repository(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "default_weights_dir", lambda: tmp_path / "rally-ai" / "models")
    assert ps.default_output_dir() == tmp_path / "rally-ai" / "practice"
    pipeline = pp.PracticePipeline(PracticeConfig(), pp.PracticeStages())
    staged = pipeline.staged_path(Path("C:/v/My Wall.mp4"), 0.0, 10.0, None)
    assert staged.parent == tmp_path / "rally-ai" / "practice"
    assert staged.name == "My_Wall_0.0-10.0.practice.json"


def test_session_numbers():
    events = SessionEvents(
        hits=tuple(
            PracticeEvent("hit", t, 0.02, None, Provenance.MEASURED, 0.8, ("kink",), "")
            for t in (1.0, 2.0, 3.5, 10.0)
        ),
        walls=(PracticeEvent("wall", 1.5, 0.15, None, Provenance.MEASURED, 0.4, (), ""),),
        bounces=(),
        unclassified=(),
        rallies=(Rally(0, (0, 1, 2), 1.0, 3.5, "gap between hits"), Rally(1, (3,), 10, 10, "x")),
    )
    assert ps.tempo_intervals(events) == [1.0, 1.5]
    assert ps.hit_to_wall(events, 4.0) == [0.5]
    stats = ps.session_stats(events, {}, {}, 4.0)
    assert stats["hits_per_rally"] == {
        "mean": 2.0, "median": 2.0, "longest": 3, "lengths": [3, 1],
    }
    assert stats["tempo_seconds"]["median"] == 1.25
    empty = SessionEvents((), (), (), (), ())
    blank = ps.session_stats(empty, {}, {}, 4.0)
    assert blank["hits_per_rally"]["mean"] is None and blank["tempo_seconds"] is None
    assert ps._spread([0.0, 0.0])["cv"] is None


def test_not_measured_and_loading(tmp_path):
    lines = ps.not_measured(calibrated=True, audio=False, pose=True)
    assert any("No sound" in line for line in lines)
    assert not any("No floor calibration" in line for line in lines)
    path = tmp_path / "s.practice.json"
    ps.write_session(path, {"kind": "practice_session"})
    assert ps.load_session(path) == {"kind": "practice_session"}
    path.write_text('{"kind": "match"}')
    with pytest.raises(ValueError, match="not a staged practice session"):
        ps.load_session(path)
    path.write_text("{bad")
    with pytest.raises(ValueError, match="not valid JSON"):
        ps.load_session(path)


def test_per_frame_tracks_are_written_compactly_and_read_back_whole(tmp_path):
    """An hour at 60 fps is tens of thousands of track values; one per line
    (indent=2) made the file ~11 MB and slow to parse on every status poll
    (critic T2). The readable top stays indented; the tracks go on one line."""
    tracks = {
        "frame_size": [1280, 720],
        "player": {"pts": [i / 60 for i in range(3000)], "box": [[1.0, 2.0, 3.0, 4.0]] * 3000},
        "ball": {"pts": [0.5, 0.6], "xy": [[10.5, 20.5], [11.0, 21.0]], "measured": [True, False]},
    }
    session = {"kind": "practice_session", "summary": {"hits": 3}, "tracks": tracks}
    path = ps.write_session(tmp_path / "s.practice.json", session)
    assert ps.load_session(path) == session
    text = path.read_text("utf-8")
    assert len(text.splitlines()) < 15
    assert '\n  "summary": {\n    "hits": 3\n  }' in text
    bare = ps.write_session(tmp_path / "t.practice.json", {"kind": "practice_session"})
    assert ps.load_session(bare) == {"kind": "practice_session"}
    assert json.loads(ps.session_text({"tracks": {"pts": [1, 2]}})) == {"tracks": {"pts": [1, 2]}}


def test_bounce_context_states():
    scene = S.simulate("FFF", volley=True)
    ball = S.ball_track(scene)
    hits = tuple(
        PracticeEvent("hit", t, 0.02, None, Provenance.MEASURED, 0.8, (), "") for t in scene.hits
    )
    walls = tuple(
        PracticeEvent("wall", t, 0.02, None, Provenance.MEASURED, 0.8, (), "") for t in scene.walls
    )
    events = SessionEvents(hits, walls, (), (), ())
    bounced, followed, quiet, status = pp.bounce_context(events, ball, PracticeConfig())
    assert status[0] == "unknown" and quiet[0] == float("inf")
    assert status[1] == "not seen (followed)" and followed[1] and not bounced[1]
    assert quiet[1] == pytest.approx(scene.hits[1] - scene.walls[0])
    gappy = S.ball_track(scene, hidden=[(scene.walls[0], scene.hits[1] - 0.05)])
    assert pp.bounce_context(events, gappy, PracticeConfig())[3][1] == "unknown"
    assert not pp._flight_seen(ball, 100.0, 101.0, 0.5)


def test_strokes_unknown_without_a_box(tmp_path, video):
    session = Session("FF")

    class Nobody(Player):
        def detect(self, _image):
            return []

    pipeline = pp.PracticePipeline(
        PracticeConfig(output_dir=tmp_path), _stages(session, person_detector=Nobody())
    )
    data = json.loads(pipeline.run(video).read_text())
    assert data["hits"] == []
    assert data["stats"]["strokes"][UNKNOWN] == 0
    assert data["unclassified"]["count"] > 0


def test_the_session_keeps_per_frame_tracks_for_overlays(tmp_path, video):
    session = Session("FBFB")
    pipeline = pp.PracticePipeline(PracticeConfig(output_dir=tmp_path / "out"), _stages(session))
    data = json.loads(pipeline.run(video).read_text())
    tracks = data["tracks"]
    assert tracks["frame_size"] == [WIDTH, 360]
    player, ball = tracks["player"], tracks["ball"]
    assert player["source"] == "fake-person" and len(player["pts"]) > 10
    assert len(player["pts"]) == len(player["box"]) == len(player["confidence"])
    assert len(ball["pts"]) == len(ball["xy"]) == len(ball["measured"]) > 10
    assert any(ball["measured"])
    assert all(isinstance(seen, bool) for seen in ball["measured"])
    # Nothing in it is a speed or a world position.
    assert not {"speed", "velocity", "court_xy"} & set(ball)
    # The player's track reads back exactly, interpolating as the run did.
    track = ps.player_from_tracks(tracks)
    assert track.max_interpolation_seconds == player["max_interpolation_seconds"]
    middle = (player["pts"][0] + player["pts"][1]) / 2
    found = track.at(middle)
    assert found is not None and found.provenance is Provenance.INTERPOLATED
    assert track.at(player["pts"][0]).box == tuple(player["box"][0])


def test_a_session_built_without_tracks_has_no_tracks_key():
    events = SessionEvents(hits=(), walls=(), bounces=(), unclassified=())
    data = ps.build_session(
        video={},
        events=events,
        strokes={},
        bounce_status={},
        positions={},
        ground={"plane": None},
        ball_quality={},
        player_quality={},
        audio={},
        models_used={},
        notes=[],
        max_hit_gap=2.0,
        unclassified_kept=5,
    )
    assert "tracks" not in data
