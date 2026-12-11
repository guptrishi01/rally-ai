"""Tests for the ball detector's conditions reference and comparing a run with it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tracking import conditions
from tracking.ball import SceneStats
from tracking.config import RetrainingConfig
from tracking.video import VideoUnreadableError

from .conftest import SIZE


def _samples(low=100.0, high=124.0, rgb=(82.0, 119.0, 169.0), count=25):
    """Samples of a court whose brightness ranges from low to high, colour fixed."""
    return [
        conditions.ConditionSample(
            float(k), float(b), 24.0, tuple(v * b / 114.0 for v in rgb), -90.0
        )
        for k, b in enumerate(np.linspace(low, high, count))
    ]


def _reference(**kwargs):
    return conditions.build_reference(
        _samples(**kwargs),
        video={"name": "match.mp4", "sha256": "f" * 64},
        detector="motion-ball",
        measured="2026-11-25",
        method="test",
    )


def _scene(brightness, rgb):
    return SceneStats(30, brightness, 20.0, tuple(float(v) for v in rgb), -80.0)


def test_chromaticity_drops_brightness_out():
    assert conditions.chromaticity((10, 20, 30)) == pytest.approx(
        conditions.chromaticity((100, 200, 300))
    )
    assert conditions.chromaticity((0, 0, 0)) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_a_frame_is_sampled_over_the_court_surface(calibration):
    image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    image[:] = (90, 120, 170)
    sample = conditions.sample_image(image, calibration, 12.5)
    assert sample.pts == 12.5
    assert sample.court_rgb == pytest.approx((90.0, 120.0, 170.0))
    assert sample.contrast == pytest.approx(0.0)
    assert conditions.ConditionSample.from_dict(sample.to_dict()) == sample


def test_sample_times_are_evenly_spaced_and_refuse_a_zero_step():
    assert conditions.sample_times(0.0, 60.0, 20.0) == [0.0, 20.0, 40.0, 60.0]
    assert conditions.sample_times(5.0, 4.0, 1.0) == []
    with pytest.raises(ValueError):
        conditions.sample_times(0.0, 1.0, 0.0)


def test_sampling_a_video_reports_moments_it_could_not_decode(calibration, tmp_path):
    image = np.full((SIZE[1], SIZE[0], 3), 100, dtype=np.uint8)

    def reader(_path, moment):
        if moment == 20.0:
            raise VideoUnreadableError("no frame there")
        return moment + 0.01, image

    samples, failed = conditions.sample_video(
        tmp_path / "v.mp4", [0.0, 20.0, 40.0], calibration, reader=reader
    )
    assert [s.pts for s in samples] == [0.01, 40.01] and failed == [20.0]


def test_the_real_decoder_is_used_by_default(calibration, steady_video):
    samples, failed = conditions.sample_video(steady_video, [0.5, 99.0], None)
    assert len(samples) == 1 and failed == [99.0]
    assert 0 < samples[0].brightness < 255


def test_a_reference_summarises_spread_and_round_trips(tmp_path):
    reference = conditions.build_reference(
        _samples(),
        video={"name": "match.mp4", "sha256": "f" * 64},
        detector="motion-ball",
        measured="2026-11-25",
        method="25 frames",
        failed_samples=2,
        tracking={"rally_coverage": 0.88, "rally_mean_confidence": 0.43},
        extra={"note": "test"},
    )
    assert reference.brightness.minimum == 100.0 and reference.brightness.maximum == 124.0
    assert reference.chroma_distance.maximum < 1e-6
    path = reference.save(tmp_path / "ref" / "reference.json")
    assert conditions.load_reference(path) == reference
    assert json.loads(path.read_text())["format"] == conditions.REFERENCE_FORMAT


def test_a_missing_or_foreign_reference_reads_as_none(tmp_path, caplog):
    assert conditions.load_reference(None) is None
    assert conditions.load_reference(tmp_path / "missing.json") is None
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"format": 99}))
    assert conditions.load_reference(other) is None
    assert "No usable conditions reference" in caplog.text


def test_a_spread_needs_values():
    with pytest.raises(ValueError):
        conditions.Spread.of([])
    with pytest.raises(ValueError):
        conditions.build_reference([], video={}, detector="d", measured="2026-11-25", method="none")


def test_limits_take_the_larger_of_the_measured_spread_and_the_floor():
    reference = _reference()
    config = RetrainingConfig()
    bounds = conditions.limits(reference, config)
    margin = max(3 * reference.brightness.std, 0.25 * reference.brightness.p50)
    assert bounds["dim_below"] == pytest.approx(100.0 - margin, abs=0.01)
    assert bounds["bright_above"] == pytest.approx(124.0 + margin, abs=0.01)
    assert bounds["chroma_above"] == pytest.approx(0.03, abs=1e-4)
    wide = conditions.limits(reference, RetrainingConfig(sigmas=100.0))
    assert wide["dim_below"] < bounds["dim_below"]


def test_footage_like_the_reference_raises_nothing():
    check = conditions.compare(_scene(112.0, (80, 117, 166)), _reference())
    assert check.compared and check.conditions == ()
    assert check.measures["reference_video"] == "match.mp4"


def test_night_footage_is_named_as_darker_than_the_tuning_conditions():
    check = conditions.compare(_scene(45.0, (32, 47, 66)), _reference())
    assert len(check.conditions) == 1
    assert check.conditions[0].startswith(
        "footage much darker than the conditions the ball detector was tuned on: court "
        "brightness 45 against 100-124 on the reference recording (40% of its median)"
    )


def test_glare_and_a_clay_court_are_named():
    check = conditions.compare(_scene(210.0, (200, 120, 70)), _reference())
    assert len(check.conditions) == 2
    assert check.conditions[0].startswith("footage much brighter")
    assert "a court colour unlike the reference's (RGB 200, 120, 70" in check.conditions[1]


def test_footage_at_a_much_lower_resolution_is_named():
    reference = conditions.build_reference(
        _samples(),
        video={"name": "match.mp4", "width": 1920, "height": 1080},
        detector="motion-ball",
        measured="2026-11-25",
        method="test",
    )
    scene = _scene(112.0, (80, 117, 166))
    small = conditions.compare(scene, reference, image_size=(960, 540))
    assert len(small.conditions) == 1
    assert small.conditions[0].startswith("footage recorded at 960x540, lower than the 1920x1080")
    assert small.measures["image_size"] == [960, 540]
    assert conditions.compare(scene, reference, image_size=(1920, 1080)).conditions == ()
    # A reference that does not say its own size cannot judge resolution.
    assert conditions.compare(scene, _reference(), image_size=(960, 540)).conditions == ()


def test_footage_at_a_much_lower_frame_rate_is_named():
    reference = conditions.build_reference(
        _samples(),
        video={"name": "match.mp4", "nominal_fps": 60.0},
        detector="motion-ball",
        measured="2026-11-25",
        method="test",
    )
    scene = _scene(112.0, (80, 117, 166))
    slow = conditions.compare(scene, reference, fps=30.0)
    assert len(slow.conditions) == 1 and slow.conditions[0].startswith(
        "footage recorded at 30 frames per second, fewer than the 60"
    )
    assert slow.measures["fps"] == 30.0 and slow.measures["reference_fps"] == 60.0
    assert conditions.compare(scene, reference, fps=59.72).conditions == ()
    assert conditions.compare(scene, _reference(), fps=30.0).conditions == ()


def test_without_a_scene_or_a_reference_nothing_is_compared():
    assert not conditions.compare(None, _reference()).compared
    check = conditions.compare(_scene(45.0, (1, 1, 1)), None)
    assert not check.compared and check.conditions == ()
    assert check.measures["scene"]["brightness"] == 45.0


# --------------------------------------------------------------------------
# Frame-to-frame crispness (a slow shutter or motion blur)
# --------------------------------------------------------------------------


def _moving_square(count=12, step=9, size=(160, 120), side=10):
    """Grey frames of a bright square crossing a dark field, sharp."""
    frames = []
    for k in range(count):
        image = np.full((size[1], size[0]), 40, dtype=np.uint8)
        x = 5 + k * step
        image[50 : 50 + side, x : x + side] = 220
        frames.append(image)
    return frames


def _blended(frames, width=3):
    """The same frames with `width` consecutive ones averaged (a slow shutter)."""
    stack = np.stack(frames).astype(np.float32)
    return [
        np.rint(stack[k : k + width].mean(axis=0)).astype(np.uint8)
        for k in range(len(frames) - width + 1)
    ]


def test_a_sharp_moving_thing_is_crisper_than_the_same_thing_smeared():
    sharp, moving = conditions.crispness(_moving_square())
    smeared, _ = conditions.crispness(_blended(_moving_square()))
    assert moving > 0
    assert sharp > 1.5 and smeared < 0.6 * sharp
    # Brightness and contrast cancel: a dimmer copy reads the same.
    dim, _ = conditions.crispness([(f * 0.5).astype(np.uint8) for f in _moving_square()])
    assert dim == pytest.approx(sharp, rel=0.05)


def test_wide_colour_frames_are_reduced_to_the_measure_width():
    wide = [
        np.repeat(np.kron(f, np.ones((10, 10), dtype=np.uint8))[:, :, None], 3, axis=2)
        for f in _moving_square(count=5)
    ]
    assert wide[0].shape[1] > conditions.CRISPNESS_WIDTH
    value, _ = conditions.crispness(wide)
    assert value is not None and value > 1.0


def test_crispness_says_nothing_when_nothing_moved_or_too_few_frames():
    still = [np.full((60, 80), 90, dtype=np.uint8)] * 5
    assert conditions.crispness(still) == (None, 0)
    assert conditions.crispness(_moving_square(count=2))[0] is None
    with pytest.raises(ValueError, match="same size"):
        conditions.crispness([np.zeros((10, 10), np.uint8), np.zeros((12, 10), np.uint8)])


def test_bursts_are_measured_and_the_ones_that_cannot_say_are_listed(tmp_path):
    def reader(_path, start, _end):
        if start == 2.0:
            raise VideoUnreadableError("no frames")
        return _moving_square() if start == 0.0 else [np.zeros((20, 20), np.uint8)] * 4

    reading = conditions.sample_crispness(tmp_path / "v.mp4", [0.0, 1.0, 2.0], 0.5, reader=reader)
    assert len(reading.values) == 1 and reading.quiet == (1.0,) and reading.failed == (2.0,)
    assert reading.median == pytest.approx(reading.values[0])
    data = reading.to_dict()
    assert data["burst_seconds"] == 0.5 and data["failed"] == [2.0]
    assert conditions.CrispnessReading(()).median is None
    assert conditions.CrispnessReading(()).to_dict()["median"] is None


def test_the_real_decoder_reads_bursts_by_default(steady_video):
    reading = conditions.sample_crispness(steady_video, [0.0, 1.0], 1.0)
    assert len(reading.values) + len(reading.quiet) == 2 and not reading.failed


def _crisp_reference(values=(1.2, 1.4, 1.6)):
    return conditions.build_reference(
        _samples(),
        video={"name": "match.mp4"},
        detector="motion-ball",
        measured="2026-12-10",
        method="test",
        crispness=values,
    )


def test_a_reference_keeps_its_measured_crispness(tmp_path):
    reference = _crisp_reference()
    assert reference.crispness.p50 == pytest.approx(1.4)
    path = reference.save(tmp_path / "ref.json")
    assert conditions.load_reference(path) == reference
    older = json.loads(path.read_text(encoding="utf-8"))
    del older["crispness"]
    assert conditions.ConditionsReference.from_dict(older).crispness is None
    assert _reference().crispness is None


def test_smeared_footage_is_named_and_sharp_footage_is_not():
    scene = _scene(112.0, (80, 117, 166))
    smeared = conditions.compare(scene, _crisp_reference(), crispness=0.4)
    assert len(smeared.conditions) == 1
    assert smeared.conditions[0].startswith(
        "moving things smeared from frame to frame, unlike the footage the ball detector was "
        "tuned on: crispness 0.40 against a median of 1.40 on the reference recording (29%)"
    )
    assert smeared.measures["crispness_below"] == pytest.approx(0.84)
    sharp = conditions.compare(scene, _crisp_reference(), crispness=1.0)
    assert sharp.conditions == () and sharp.measures["crispness_compared"]
    # Without a measured reference spread, crispness is recorded, not judged.
    unknown = conditions.compare(scene, _reference(), crispness=0.4)
    assert unknown.conditions == () and unknown.measures["crispness_compared"] is False
    assert unknown.measures["crispness"] == 0.4
