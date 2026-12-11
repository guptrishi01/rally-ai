"""Tests for looking inside a tracked chunk for a court that moved (`tracking.drift`)."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from tracking import drift
from tracking.calibrate import CalibrationResult
from tracking.config import PipelineConfig, TrackerConfig

from .conftest import render_court


def _shifted(calibration, dx, dy):
    """The calibration with the whole picture moved by (dx, dy) pixels."""
    move = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
    homography = move @ calibration.homography
    return replace(calibration, homography=homography, inverse=np.linalg.inv(homography))


def _moved_picture(image, dx, dy):
    """The frame as a camera moved by (dx, dy) pixels would show it."""
    height, width = image.shape[:2]
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, move, (width, height), borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def picture(camera):
    """A clean court frame from the standard camera, no grain."""
    return render_court(camera, noise=0.0)


def test_looks_are_spread_through_a_chunk_and_end_at_its_end():
    assert drift.probe_moments(0.0, 150.0, 1000.0, 75.0, 3.0) == [75.0, 147.0]
    # The run's last chunk stops short of the run's end, where no frame may be.
    assert drift.probe_moments(900.0, 1000.0, 1000.0, 75.0, 3.0) == [975.0, 996.5]
    # A regular look as close to the last one as a look is long is dropped.
    assert drift.probe_moments(0.0, 79.0, 1000.0, 75.0, 3.0) == [76.0]
    assert drift.probe_moments(0.0, 2.0, 1000.0, 75.0, 3.0) == []
    assert drift.probe_moments(0.0, 150.0, 1000.0, None, 3.0) == []
    assert drift.probe_moments(0.0, 150.0, 1000.0, 0.0, 3.0) == []


def test_a_look_is_a_few_frames_spread_over_its_span():
    assert drift.frame_times(10.0, 3.0, 3) == [10.0, 11.5, 13.0]
    assert drift.frame_times(10.0, 3.0, 1) == [10.0]
    assert drift.frame_times(10.0, 3.0, 0) == [10.0]
    frames = {10.0: np.full((4, 4, 3), 10, np.uint8), 11.0: np.full((4, 4, 3), 30, np.uint8),
              12.0: np.full((4, 4, 3), 20, np.uint8)}  # fmt: skip
    assert (drift.look(frames.__getitem__, [10.0, 11.0, 12.0]) == 20).all()


def test_a_court_where_it_was_is_steady_without_calibrating_again(calibration, picture):
    def never(*_):
        raise AssertionError("a steady look should not re-calibrate")

    probe = drift.judge_probe(
        picture, calibration, chunk=0, since=0.0, at=75.0, config=TrackerConfig(),
        calibrator=never,
    )  # fmt: skip
    assert probe.status == drift.STEADY and probe.drift_px is None
    assert probe.alignment_px <= TrackerConfig().pipeline.drift_screen_px


def test_a_court_that_moved_is_measured_and_confirmed(calibration, picture):
    moved = _moved_picture(picture, 24.0, 18.0)
    probe = drift.judge_probe(
        moved, calibration, chunk=2, since=300.0, at=375.0, config=TrackerConfig()
    )
    assert probe.status == drift.MOVED
    assert probe.drift_px == pytest.approx(30.0, abs=3.0)
    assert probe.fresh_alignment_px < probe.alignment_px
    assert probe.to_dict()["chunk"] == 2 and probe.to_dict()["drift_px"] == round(probe.drift_px, 2)


def test_a_fresh_calibration_that_fits_no_better_is_not_believed(calibration, picture):
    elsewhere = _shifted(calibration, 15.0, 0.0)
    config = TrackerConfig(pipeline=PipelineConfig(drift_screen_px=0.0))
    probe = drift.judge_probe(
        picture, calibration, chunk=0, since=0.0, at=75.0, config=config,
        calibrator=lambda *_: CalibrationResult(elsewhere, None, elsewhere.quality),
    )  # fmt: skip
    assert probe.status == drift.NOT_CONFIRMED and probe.drift_px == pytest.approx(15.0)


def test_a_small_movement_is_steady_and_a_huge_one_is_another_placement(calibration, picture):
    config = TrackerConfig(pipeline=PipelineConfig(drift_screen_px=0.0))

    def judged(dx):
        other = _shifted(calibration, dx, 0.0)
        return drift.judge_probe(
            picture, calibration, chunk=0, since=0.0, at=75.0, config=config,
            calibrator=lambda *_: CalibrationResult(other, None, other.quality),
        )  # fmt: skip

    small = judged(2.0)
    assert small.status == drift.STEADY and small.drift_px == pytest.approx(2.0)
    assert judged(600.0).status == drift.OTHER_PLACEMENT
    unlimited = PipelineConfig(drift_screen_px=0.0, max_recalibrate_jump=None)
    anywhere = TrackerConfig(pipeline=unlimited)
    far = _shifted(calibration, 600.0, 0.0)
    probe = drift.judge_probe(
        picture, calibration, chunk=0, since=0.0, at=75.0, config=anywhere,
        calibrator=lambda *_: CalibrationResult(far, None, far.quality),
    )  # fmt: skip
    assert probe.status == drift.NOT_CONFIRMED  # nothing of that court is in the frame


def test_a_look_that_cannot_be_judged_says_why(calibration, picture):
    dark = np.zeros_like(picture)
    blank = drift.judge_probe(dark, calibration, chunk=0, since=0.0, at=1.0, config=TrackerConfig())
    assert blank.status == drift.UNJUDGED and blank.reason == "no painted line was visible"
    moved = _moved_picture(picture, 24.0, 18.0)
    refused = drift.judge_probe(
        moved, calibration, chunk=0, since=0.0, at=1.0, config=TrackerConfig(),
        calibrator=lambda *_: CalibrationResult(None, "only 2 lines confirmed"),
    )  # fmt: skip
    assert refused.status == drift.UNJUDGED and refused.reason == "only 2 lines confirmed"
    assert refused.alignment_px is not None


def _probe(status, drift_px=None, at=75.0, chunk=0):
    return drift.DriftProbe(chunk, at - 75.0, at, status, 1.0, drift_px, 0.5)


def test_the_note_names_each_span_and_its_size():
    assert drift.drift_notes([_probe(drift.STEADY), _probe(drift.NOT_CONFIRMED, 9.0)], 3.0) == []
    (note,) = drift.drift_notes([_probe(drift.STEADY), _probe(drift.MOVED, 31.6, at=147.0)], 3.0)
    assert note.startswith(drift.NOTE_START)
    assert note.startswith("The court moved in the picture")  # what the bench reads
    assert "between 72s and 150s, by 32px" in note and "(largest 32px" in note
    many = [_probe(drift.MOVED, float(10 + k), at=75.0 * (k + 1)) for k in range(10)]
    (long,) = drift.drift_notes(many, 3.0)
    assert " and 2 more" in long and "(largest 19px" in long


def test_the_block_counts_every_look():
    probes = [
        _probe(drift.STEADY),
        _probe(drift.MOVED, 12.0),
        _probe(drift.NOT_CONFIRMED, 8.0),
        _probe(drift.OTHER_PLACEMENT, 900.0),
        drift.DriftProbe(1, 150.0, 225.0, drift.UNJUDGED, reason="no frame"),
    ]
    block = drift.drift_block(probes, 3.0)
    assert block["looks"] == 5 and block["recalibrated"] == 3
    assert block["moved"] == 1 and block["unjudged"] == 1 and block["other_placement"] == 1
    assert block["largest_px"] == 12.0 and block["span_seconds"] == 3.0
    assert block["probes"][4]["reason"] == "no frame"
    assert drift.drift_block([], 3.0)["largest_px"] is None


def test_a_look_no_worse_than_the_chunk_s_opening_frames_is_steady(calibration, picture):
    moved = _moved_picture(picture, 24.0, 18.0)

    def never(*_):
        raise AssertionError("no rise, so no fresh calibration")

    same = drift.judge_probe(
        moved, calibration, chunk=0, since=0.0, at=75.0, config=TrackerConfig(),
        calibrator=never, start=lambda: 99.0,
    )  # fmt: skip
    assert same.status == drift.STEADY and same.start_alignment_px == 99.0
    assert same.to_dict()["start_alignment_px"] == 99.0
    rose = drift.judge_probe(
        moved, calibration, chunk=0, since=0.0, at=75.0, config=TrackerConfig(),
        start=lambda: 0.2,
    )  # fmt: skip
    assert rose.status == drift.MOVED and rose.start_alignment_px == 0.2
    unknown = drift.judge_probe(
        moved, calibration, chunk=0, since=0.0, at=75.0, config=TrackerConfig(),
        start=lambda: None,
    )  # fmt: skip
    assert unknown.status == drift.MOVED and unknown.start_alignment_px is None
