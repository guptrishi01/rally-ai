"""Builders shared by the benchmark tests: a tracker view with a ball track."""

from __future__ import annotations

import numpy as np

from tests.swingvision_import.tracked_match import tracked_record
from tracking import benchmark
from tracking.stitch import CompactBallTrack

FPS = 50.0


def ball_track(start: float = 0.0, end: float = 60.0) -> CompactBallTrack:
    """A ball track at 50 fps: measured near the start of each point, else unknown.

    Frames in [10, 13.5] and [20, 26.5] carry a ball: measured and
    confident in their first half, weak (low confidence) after, bridged at
    the very end. Positions: far half (y=400) before 12 s, near (y=800)
    after.
    """
    frames = np.arange(int(start * FPS), int(end * FPS))
    pts = frames / FPS
    state = np.zeros(len(frames), dtype=np.int8)
    confidence = np.zeros(len(frames))
    xy = np.full((len(frames), 2), np.nan)
    for low, high in ((10.0, 13.5), (20.0, 26.5)):
        inside = (pts >= low) & (pts <= high)
        state[inside] = 1
        middle = (low + high) / 2
        confidence[inside] = np.where(pts[inside] < middle, 0.9, 0.2)
        xy[inside] = np.stack(
            [np.full(inside.sum(), 900.0), np.where(pts[inside] < 12, 400.0, 800.0)], axis=1
        )
        tail = inside & (pts > high - 0.1)
        state[tail] = 2
    return CompactBallTrack(
        frame_numbers=frames,
        frame_pts=pts,
        state=state,
        confidence=confidence,
        image_xy=xy,
        segment=np.where(state > 0, 0, -1),
        image_size=(1920, 1080),
        source="test-ball",
    )


def view(record=None, *, with_ball: bool = True) -> benchmark.TrackerView:
    """The synthetic match's tracker view, with ball, bounces and nets."""
    record = record or tracked_record()
    out = benchmark.tracker_view(record, read_checkpoints=False)
    if with_ball:
        out.ball = benchmark.BallLookup.from_track(ball_track())
        out.bounces = [
            {"pts": 10.5, "image_xy": [900, 300], "half": "far", "confidence": 0.8},
            {"pts": 11.6, "image_xy": [900, 800], "half": "near", "confidence": 0.8},
            {"pts": 40.0, "image_xy": [900, 800], "half": "near", "confidence": 0.8},
        ]
        out.nets = [{"pts": 26.2, "image_xy": [900, 520], "confidence": 0.7}]
    return out


def config(tmp_path, **kwargs) -> benchmark.BenchmarkConfig:
    """Benchmark settings writing into a temporary folder."""
    kwargs.setdefault("ball_frames", 12)
    kwargs.setdefault("rally_windows", 4)
    kwargs.setdefault("gap_windows", 3)
    return benchmark.BenchmarkConfig(labels_dir=tmp_path / "labels", **kwargs)
