"""Timing and the render loop, with synthetic frames and a recording encoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from outputs import render
from outputs.media import EncodeSettings, MediaInfo
from outputs.timeline import Timeline
from tests.outputs.conftest import fake_artifacts

INFO = MediaInfo(Path("rec.mp4"), 70.0, 64, 36, "hevc", 60.0, 0.0, "aac", 48000, "mono")
SETTINGS = EncodeSettings("h264", "libx264", ("-crf", "22"), "mpegts")


@dataclass
class Frame:
    pts: float
    image: np.ndarray


def _frames(times):
    """Frames whose bottom-right pixel encodes their index."""
    out = []
    for index, moment in enumerate(times):
        image = np.zeros((36, 64, 3), dtype=np.uint8)
        image[-1, -1] = (index % 256, index // 256, 7)
        out.append(Frame(moment, image))
    return out


class Recorder:
    """Stands in for FrameEncoder; keeps what it was given."""

    made: list = []

    def __init__(self, out, size, fps, settings, **kwargs):
        self.out, self.size, self.fps, self.kwargs = out, size, fps, kwargs
        self.frames: list[np.ndarray] = []
        self.closed = self.aborted = False
        Recorder.made.append(self)

    def write(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True

    def abort(self):
        self.aborted = True


def test_output_ticks_are_paced_at_the_output_rate():
    ticks = render.output_ticks(10.0, 11.0, 60.0)
    assert len(ticks) == 60 and ticks[0] == 10.0
    assert ticks[1] - ticks[0] == pytest.approx(1 / 60)
    assert len(render.output_ticks(10.0, 10.001, 60.0)) == 1
    with pytest.raises(ValueError):
        render.output_ticks(1.0, 1.0, 60.0)
    with pytest.raises(ValueError):
        render.output_ticks(1.0, 2.0, 0.0)


def test_paced_holds_a_frame_across_a_drop_and_never_invents_one():
    # 30 fps source with frames 3 and 4 dropped (a variable-rate phone file).
    times = [0.0, 1 / 30, 2 / 30, 5 / 30, 6 / 30]
    frames = _frames(times)
    ticks = render.output_ticks(0.0, 7 / 30, 30.0)
    shown = [frame.pts for _tick, frame in render.paced(frames, ticks)]
    assert shown == [0.0, 1 / 30, 2 / 30, 2 / 30, 2 / 30, 5 / 30, 6 / 30]
    # Every tick shows the latest frame at or before it.
    for tick, moment in zip(ticks, shown):
        assert moment <= tick + 1e-6
    assert list(render.paced([], ticks)) == []


def test_paced_is_lazy():
    pulled = []

    def stream():
        for frame in _frames([0.0, 0.1, 0.2, 0.3, 0.4]):
            pulled.append(frame.pts)
            yield frame

    iterator = render.paced(stream(), [0.0, 0.05])
    next(iterator)
    assert pulled == [0.0, 0.1]


def test_render_draws_each_frame_at_its_own_pts(record):
    timeline = Timeline(record, fake_artifacts())
    asked = []
    original = timeline.state

    def spy(pts):
        asked.append(pts)
        return original(pts)

    timeline.state = spy
    times = [9.75 + k / 50 for k in range(150)]  # 50 fps source
    source = _frames(times)
    Recorder.made.clear()
    result = render.render_overlay_segment(
        Path("x.ts"),
        timeline,
        10.0,
        11.0,
        Path("out.ts"),
        INFO,
        SETTINGS,
        fps=60.0,
        frame_source=lambda video, start, end: iter(source),
        encoder_factory=Recorder,
    )
    encoder = Recorder.made[-1]
    assert result.frames == 60 == len(encoder.frames) and encoder.closed
    assert encoder.kwargs["audio"] == (Path("x.ts"), 10.0, 11.0, INFO)
    assert encoder.kwargs["duration"] == pytest.approx(1.0)
    ticks = render.output_ticks(10.0, 11.0, 60.0)
    for tick, written in zip(ticks, encoder.frames):
        index = int(written[-1, -1, 0]) + 256 * int(written[-1, -1, 1])
        assert times[index] <= tick + 1e-6 < times[index] + 1 / 50 + 1e-6
    # The overlay was drawn from source frame timestamps, once per frame.
    assert set(asked) <= set(times) and len(asked) == len(set(asked))


def test_render_scales_and_aborts_on_failure(record):
    timeline = Timeline(record)
    source = _frames([9.9 + k / 60 for k in range(80)])
    Recorder.made.clear()
    render.render_overlay_segment(
        Path("x"),
        timeline,
        10.0,
        10.5,
        Path("o"),
        INFO,
        SETTINGS,
        width=32,
        frame_source=lambda *a: iter(source),
        encoder_factory=Recorder,
    )
    assert Recorder.made[-1].frames[0].shape == (18, 32, 3)
    with pytest.raises(ValueError):
        render.render_overlay_segment(
            Path("x"),
            timeline,
            10.0,
            10.5,
            Path("o"),
            INFO,
            SETTINGS,
            frame_source=lambda *a: iter([]),
            encoder_factory=Recorder,
        )
    assert Recorder.made[-1].aborted


def test_title_segment_writes_a_still_with_silent_audio():
    Recorder.made.clear()
    result = render.render_title_segment(
        Path("t.ts"), ["Set 1"], (64, 36), 0.5, 30.0, SETTINGS, INFO, encoder_factory=Recorder
    )
    encoder = Recorder.made[-1]
    assert result.frames == 15 == len(encoder.frames)
    assert encoder.kwargs["silent_audio"] is INFO and encoder.closed


def test_even_size():
    assert render.even_size(1920, 1080, None) == (1920, 1080)
    assert render.even_size(1920, 1080, 1281) == (1280, 720)
    assert render.even_size(1919, 1081, 4000) == (1918, 1080)


def test_render_reports_progress_every_30_frames_and_at_the_end(record):
    timeline = Timeline(record, fake_artifacts())
    source = _frames([9.75 + k / 50 for k in range(150)])
    reports = []
    render.render_overlay_segment(
        Path("x.ts"),
        timeline,
        10.0,
        11.25,  # 75 frames at 60 fps: reports at 30, 60 and the last
        Path("out.ts"),
        INFO,
        SETTINGS,
        fps=60.0,
        frame_source=lambda video, start, end: iter(source),
        encoder_factory=Recorder,
        progress=reports.append,
        segment=(2, 3),
    )
    assert [(r.frames_done, r.frames_total) for r in reports] == [(30, 75), (60, 75), (75, 75)]
    assert {(r.stage, r.segment, r.segments) for r in reports} == {("rendering", 2, 3)}
    assert reports[-1].message == "segment 2/3: frame 75/75"
