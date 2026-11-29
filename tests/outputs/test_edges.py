"""Edge paths: every overlay element drawn, refusals, and failure handling."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from outputs import artifacts, highlights, match_view, media, overlay, render
from outputs.match_view import ScoreState
from outputs.media import EncodeSettings, MediaInfo
from outputs.schema_check import validate
from outputs.timeline import Timeline
from tests.outputs.conftest import fake_artifacts

INFO = MediaInfo(Path("rec.mp4"), 70.0, 640, 360, "hevc", 60.0, 0.0, "aac", 48000, "mono")


@pytest.fixture
def timeline(record):
    return Timeline(record, fake_artifacts())


@pytest.mark.parametrize("moment", [10.6, 11.65, 13.5, 20.0, 25.2, 31.6, 40.0, 61.5, 66.0])
def test_every_moment_composes(timeline, moment):
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    out = overlay.compose(frame, timeline.state(moment), timeline)
    assert out.shape == frame.shape


def test_outcome_line_is_drawn_once_the_point_is_over(monkeypatch, timeline):
    drawn = []
    original = overlay._text

    def spy(image, text, *args, **kwargs):
        drawn.append(text)
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(overlay, "_text", spy)
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    overlay.compose(frame, timeline.state(12.5), timeline)
    assert not any(t.startswith("Point to") for t in drawn)
    drawn.clear()
    overlay.compose(frame, timeline.state(13.5), timeline)
    assert "Point to Pat Host - tracker call, unconfirmed" in drawn


def test_unknown_hitter_is_grey(timeline):
    shot = replace(timeline.shots[0], is_host=None)
    assert overlay._player_color(shot, timeline.config) == timeline.config.unknown_rgb


def test_score_lines_mark_tiebreaks_and_break_points(timeline):
    def lines(score):
        state = SimpleNamespace(point=SimpleNamespace(view=SimpleNamespace(score=score)))
        return [text for text, _ in overlay.score_lines(state, timeline)]

    breaking = ScoreState(1, 3, 4, False, 1, 1, 0, 1, 3, 0, True)
    assert lines(breaking)[-1] == "BREAK POINT"
    tiebreak = ScoreState(1, 13, 9, True, 6, 6, 0, 5, 3, 0, True)
    assert lines(tiebreak)[2].endswith("(tiebreak)") and "pts 5" in lines(tiebreak)[0]
    unknown_games = ScoreState(1, 5, 1, False, 2, 1, 1, 0, 0, 0, False)
    assert "(+1 game(s) unknown)" in lines(unknown_games)[2]


def test_title_mentions_a_break_point(record):
    view = match_view.build_views(record)[0]
    view = replace(view, score=ScoreState(1, 1, 5, False, 0, 0, 0, 1, 3, 0, True))
    assert "Break point" in highlights.title_lines(view, "Pat", "Opp")


def test_schema_checker_reports_and_refuses():
    schema = {
        "type": "object",
        "required": ["a"],
        "additionalProperties": False,
        "properties": {"a": {"const": 1}, "b": {"type": "string"}},
    }
    problems = validate({"b": 2, "c": 3}, schema)
    assert any("missing 'a'" in p for p in problems)
    assert any("unexpected 'c'" in p for p in problems)
    assert any("$.b: expected ['string']" in p for p in problems)
    assert any("expected 1" in p for p in validate({"a": 2}, schema))
    with pytest.raises(ValueError, match="Unsupported"):
        validate(1, {"minimum": 0})
    with pytest.raises(ValueError, match="local"):
        validate(1, {"$ref": "http://elsewhere"})


def test_clip_of_a_point_uses_its_span(monkeypatch, tmp_path, record):
    seen = {}
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    monkeypatch.setattr(
        media, "settings_for", lambda *a, **k: EncodeSettings("h264", "libx264", (), "mp4")
    )
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: [])

    def fake_segment(video, timeline, start, end, out, info, settings, **kwargs):
        seen.update(start=start, end=end, ball=timeline.artifacts)
        out.write_bytes(b"clip")
        return render.SegmentResult(out, start, end, 60, 0.0)

    monkeypatch.setattr(highlights, "render_overlay_segment", fake_segment)
    manifest = highlights.render_clip(record, Path("rec.mp4"), tmp_path / "p.mp4", point="s1g1p1")
    assert seen["start"] == pytest.approx(10.0 - 1.5) and seen["end"] == pytest.approx(14.2)
    assert seen["ball"] is None  # no work folder on disk: said in the notes
    assert any("ball path is not drawn" in n for n in manifest.notes)
    monkeypatch.setattr(media, "settings_for", lambda *a, **k: None)
    with pytest.raises(highlights.HighlightError, match="H.264"):
        highlights.render_clip(record, Path("rec.mp4"), tmp_path / "q.mp4", start=1, end=2)
    with pytest.raises(highlights.HighlightError, match="H.264"):
        highlights.render_reel(
            record,
            Path("rec.mp4"),
            tmp_path / "r.mp4",
            match_view.build_views(record)[:1],
            overlay=True,
        )
    record.tracking["video"]["duration"] = 999.0
    with pytest.raises(highlights.HighlightError, match="tracked recording"):
        highlights.render_reel(
            record, Path("rec.mp4"), tmp_path / "r.mp4", match_view.build_views(record)[:1]
        )


def test_artifacts_need_a_recorded_work_folder(record):
    record.tracking.pop("run")
    assert highlights._artifacts_for(record, 0.0, 1.0, None) is None


def test_checkpoints_are_read_through_the_trackers_store(tmp_path):
    # A real CheckpointStore over an empty folder: nothing readable, None.
    assert (
        artifacts.load_artifacts(tmp_path, 0.0, 1.0, chunks=[{"index": 0, "start": 0, "end": 1}])
        is None
    )


def test_events_only_window_with_no_ball_frames(tmp_path):
    class Store:
        def load_chunk(self, index):
            return SimpleNamespace(
                ball=SimpleNamespace(
                    frame_pts=np.array([50.0]),
                    image_xy=np.zeros((1, 2)),
                    state=np.ones(1, dtype=np.int8),
                ),
                bounces=(),
                nets=(
                    SimpleNamespace(pts=0.5, image_xy=None, provenance="measured", confidence=0.6),
                ),
            )

    found = artifacts.load_artifacts(
        tmp_path, 0.0, 1.0, chunks=[{"index": 0, "start": 0, "end": 1}], store=Store()
    )
    assert len(found.ball_pts) == 0 and found.nets[0].image_xy is None


def test_encoder_failures_are_reported(monkeypatch):
    monkeypatch.setattr(media, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(media, "_WORKING", {})

    def broken(*a, **k):
        raise OSError("no such program")

    assert media.encoder_works("libx264", broken) is False
    from swingvision_import import footage

    def missing():
        raise footage.FootageError("no ffmpeg")

    monkeypatch.undo()
    monkeypatch.setattr(footage, "ffmpeg_exe", missing)
    with pytest.raises(media.MediaError, match="no ffmpeg"):
        media.ffmpeg_exe()


def _ffmpeg() -> bool:
    try:
        return subprocess.run([media.ffmpeg_exe(), "-version"], capture_output=True).returncode == 0
    except (media.MediaError, OSError):
        return False


@pytest.mark.skipif(not _ffmpeg(), reason="ffmpeg not available")
def test_frame_encoder_refuses_a_wrong_sized_frame_and_can_abort(tmp_path):
    settings = media.settings_for("h264", "mp4", "ultrafast")
    silent = replace(INFO, audio_layout="stereo")
    encoder = media.FrameEncoder(
        tmp_path / "x.mp4", (64, 36), 30.0, settings, silent_audio=silent, duration=0.2
    )
    with pytest.raises(media.MediaError, match="expected 64x36"):
        encoder.write(np.zeros((10, 10, 3), dtype=np.uint8))
    encoder.abort()
    title = render.render_title_segment(
        tmp_path / "t.mp4", ["x"], (64, 36), 0.2, 30.0, settings, None
    )
    assert title.frames == 6 and media.probe(tmp_path / "t.mp4").resolution == "64x36"


def test_title_render_aborts_its_encoder_on_failure():
    class Failing:
        aborted = False

        def __init__(self, *a, **k):
            Failing.made = self

        def write(self, frame):
            raise media.MediaError("stopped")

        def abort(self):
            self.aborted = True

    with pytest.raises(media.MediaError):
        render.render_title_segment(
            Path("t"),
            ["x"],
            (64, 36),
            0.1,
            30.0,
            EncodeSettings("h264", "libx264", ()),
            None,
            encoder_factory=Failing,
        )
    assert Failing.made.aborted
