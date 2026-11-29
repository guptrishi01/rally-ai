from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from outputs import highlights, match_view, media
from outputs.config import HighlightConfig
from outputs.media import EncodeSettings, MediaInfo
from outputs.render import SegmentResult
from tests.outputs.conftest import build_record

INFO = MediaInfo(Path("rec.mp4"), 70.0, 640, 360, "hevc", 60.0, 0.0, "aac", 48000, "mono")


@pytest.fixture
def views(record):
    return match_view.build_views(record)


def test_select_longest_break_points_and_picked(views):
    chosen, _ = highlights.select_points(views, "longest", 2)
    assert [v.point_id for v in chosen] == ["s1g1p1", "s1g1p2"]  # play order
    picked, notes = highlights.select_points(views, "picked", picks=["s1g2p1", "a5", "s9g9p9"])
    assert [v.point_id for v in picked] == ["s1g1p4", "s1g2p1"]
    assert "s9g9p9" in notes[0]
    with pytest.raises(highlights.HighlightError):
        highlights.select_points(views, "break_points")  # none here...
    with pytest.raises(highlights.HighlightError):
        highlights.select_points(views, "best")


def test_break_points_skip_what_cannot_be_judged(record):
    views = match_view.build_views(record)
    # Make game 2 a break-point chance: three points to the receiver first.
    points = record.sets[0].points
    extra = [match_view.PointRecord(2, n, False, True, "winner", tracking=None) for n in (1, 2, 3)]
    for point in points[4:]:
        point.point_number += 3
    record.sets[0].points = points[:4] + extra + points[4:]
    views = match_view.build_views(record)
    chosen, notes = highlights.select_points(views, "break_points")
    assert [v.point_id for v in chosen] == ["s1g2p4"]
    assert "could not be judged" in notes[0]


def test_parse_picks():
    assert highlights.parse_picks(["s1g2p3", "12", "a7", " "]) == ({"s1g2p3"}, {12, 7})
    with pytest.raises(highlights.HighlightError):
        highlights.parse_picks(["first"])


def test_title_cards_never_state_a_suggestion_as_fact(record, views):
    lines = highlights.title_lines(views[1], "Pat", "Opp")
    assert lines[0] == "Set 1  Game 1  Point 2"
    assert lines[-1] == "Winner not called - suggestion only: Opp"
    assert highlights.title_lines(views[2], "Pat", "Opp")[-1] == "Winner unknown - not called"


def test_plan_reel_pads_and_clamps(record, views):
    config = HighlightConfig(pre_roll_seconds=15.0, post_roll_seconds=2.0)
    plan = highlights.plan_reel([views[0], views[4]], record, 62.0, config)
    assert [s.kind for s in plan] == ["title", "point", "title", "point"]
    assert plan[1].start == 0.0 and plan[1].end == pytest.approx(14.2)
    assert plan[3].end == 62.0
    no_titles = highlights.plan_reel(views[:1], record, 70.0, HighlightConfig(title_seconds=0))
    assert [s.kind for s in no_titles] == ["point"]


def test_check_video_and_require_tracked(record):
    assert highlights.check_video(record, INFO) == []
    other = MediaInfo(Path("x"), 30.0, 1280, 720, "h264", 30.0)
    problems = highlights.check_video(record, other)
    assert len(problems) == 2
    record.tracking = None
    with pytest.raises(highlights.HighlightError, match="own tracking"):
        highlights.require_tracked(record)


def test_copy_reel_copies_points_and_encodes_only_titles(monkeypatch, tmp_path, record, views):
    calls = {"cut": [], "titles": []}
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    monkeypatch.setattr(
        media,
        "settings_for",
        lambda codec, *a, **k: EncodeSettings(codec, "hevc_qsv", (), "mpegts"),
    )
    monkeypatch.setattr(media, "keyframes_between", lambda *a, **k: [7.0, 8.0, 9.5])
    monkeypatch.setattr(
        media, "run_checked", lambda command, runner=None: calls["cut"].append(command)
    )
    monkeypatch.setattr(
        media,
        "concat",
        lambda parts, out, codec, runner=None: (
            out.write_bytes(b"video"),
            calls.setdefault("concat", (parts, codec)),
        ),
    )
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: [])

    def title(out, lines, size, seconds, fps, settings, audio_like, encoder_factory=None):
        calls["titles"].append((lines, size, settings.encoder))
        return SegmentResult(out, None, None, 96, 0.0)

    monkeypatch.setattr(highlights, "render_title_segment", title)
    progress = []
    manifest = highlights.render_reel(
        record,
        Path("rec.mp4"),
        tmp_path / "reel.mp4",
        views[:1],
        progress=progress.append,
        notes=["from selection"],
    )
    methods = [s["method"] for s in manifest.segments]
    assert methods == ["title_card", "stream_copy"]
    copy = manifest.segments[1]
    assert copy["requested_start"] == pytest.approx(8.5)
    assert copy["actual_start"] == 8.0  # the keyframe before it
    assert "-c" in calls["cut"][0] and "copy" in calls["cut"][0]
    assert calls["concat"][1] == "hevc"
    assert calls["titles"][0][1] == (640, 360)
    assert manifest.resolution == "640x360" and manifest.overlay is False
    assert manifest.notes == ["from selection"]
    assert progress[-1].stage == "done"
    saved = json.loads((tmp_path / "reel.json").read_text(encoding="utf-8"))
    assert saved["schema"] == highlights.MANIFEST_SCHEMA
    assert highlights.list_rendered(tmp_path)[0]["video"] == "reel.mp4"


def test_copy_reel_drops_titles_rather_than_re_encode_points(monkeypatch, tmp_path, views):
    record = build_record()
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    monkeypatch.setattr(media, "settings_for", lambda *a, **k: None)
    monkeypatch.setattr(media, "keyframes_between", lambda *a, **k: [])
    monkeypatch.setattr(media, "run_checked", lambda command, runner=None: None)
    monkeypatch.setattr(
        media, "concat", lambda parts, out, codec, runner=None: out.write_bytes(b"v")
    )
    monkeypatch.setattr(media, "decode_errors", lambda path, runner=None: [])
    manifest = highlights.render_reel(
        record, Path("rec.mp4"), tmp_path / "r.mp4", views[:1], width=320
    )
    assert [s["method"] for s in manifest.segments] == ["stream_copy"]
    assert any("title cards were left out" in n for n in manifest.notes)
    assert any("requested width was ignored" in n for n in manifest.notes)
    assert any("No keyframe found" in n for n in manifest.notes)


def test_clip_refuses_what_it_cannot_render(monkeypatch, tmp_path, record):
    monkeypatch.setattr(media, "probe", lambda path, runner=None: INFO)
    with pytest.raises(highlights.HighlightError, match="No timed point"):
        highlights.render_clip(record, Path("rec.mp4"), tmp_path / "c.mp4", point="s9g1p1")
    with pytest.raises(highlights.HighlightError, match="start and end"):
        highlights.render_clip(record, Path("rec.mp4"), tmp_path / "c.mp4", start=5, end=4)
    record.tracking["video"]["width"] = 1920
    with pytest.raises(highlights.HighlightError, match="not the tracked recording"):
        highlights.render_clip(record, Path("rec.mp4"), tmp_path / "c.mp4", start=1, end=2)


def test_list_rendered_ignores_other_json(tmp_path):
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / "gone.json").write_text(
        json.dumps({"schema": highlights.MANIFEST_SCHEMA, "output": "gone.mp4"}), encoding="utf-8"
    )
    assert highlights.list_rendered(tmp_path) == []
    assert highlights.list_rendered(tmp_path / "missing") == []


def _ffmpeg_available() -> bool:
    try:
        return subprocess.run([media.ffmpeg_exe(), "-version"], capture_output=True).returncode == 0
    except (media.MediaError, OSError):
        return False


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not available")
def test_end_to_end_on_a_synthetic_video(tmp_path):
    """A generated test pattern (no real footage): clip with overlay, then a copy reel."""
    video = tmp_path / "rec.mp4"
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
            "testsrc2=s=320x180:r=30:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000:d=6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "15",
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
    record = build_record()
    info = media.probe(video)
    record.tracking["video"].update(width=320, height=180, duration=info.duration)
    record.tracking["calibration"]["homography"] = [[5, 0, 160], [0, -6, 170], [0, 0, 1]]
    for block in record.tracking["attempts"]:
        for trace in block["shots"]:
            trace["pts"] /= 12.0
    for row in record.tracking["shots"]:
        row["video_time"] = row["video_time"] / 12.0
    for point in record.sets[0].points:
        block = point.tracking
        block["start"], block["end"] = block["start"] / 12.0, block["end"] / 12.0
        if "folded_fault" in block:
            fault = block["folded_fault"]
            fault["start"], fault["end"] = fault["start"] / 12.0, fault["end"] / 12.0
    config = HighlightConfig(
        pre_roll_seconds=0.3,
        post_roll_seconds=0.3,
        output_fps=30.0,
        x264_preset="ultrafast",
        title_seconds=0.5,
    )
    clip = highlights.render_clip(
        record, video, tmp_path / "clip.mp4", start=0.5, end=2.0, config=config
    )
    assert clip.decode_errors == [] and clip.resolution == "320x180"
    assert clip.duration_seconds == pytest.approx(1.5, abs=0.1)
    views = match_view.build_views(record)
    reel = highlights.render_reel(
        record, video, tmp_path / "reel.mp4", views[:2], config=config, overlay=True
    )
    assert reel.decode_errors == []
    assert [s["method"] for s in reel.segments].count("encoded_overlay") == 2
    copied = highlights.render_reel(
        record, video, tmp_path / "copy.mp4", views[:2], config=config, overlay=False
    )
    assert copied.decode_errors == []
    methods = [s["method"] for s in copied.segments]
    assert methods == ["title_card", "stream_copy", "title_card", "stream_copy"]
    for segment in copied.segments[1::2]:
        assert segment["actual_start"] <= segment["requested_start"]
