"""Tests for the robustness bench's frame transforms, on synthetic frames only."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tracking import perturb, robustness
from tracking.perturb import Perturbation


def flat(value=(128, 128, 128), size=(120, 160)):
    """A uniform (H, W, 3) uint8 frame."""
    image = np.zeros((*size, 3), np.uint8)
    image[:] = value
    return image


def dot(x, y, size=(120, 160)):
    """A black frame with one bright 3x3 dot centred on (x, y)."""
    image = np.zeros((*size, 3), np.uint8)
    image[y - 1 : y + 2, x - 1 : x + 2] = 255
    return image


def centroid(image):
    """The brightness-weighted centre of a frame, (x, y)."""
    weight = image.astype(float).sum(axis=2)
    ys, xs = np.indices(weight.shape)
    return np.array([(xs * weight).sum(), (ys * weight).sum()]) / weight.sum()


def test_only_rgb_uint8_frames_are_accepted():
    with pytest.raises(ValueError, match="uint8"):
        perturb.adjust_exposure(np.zeros((4, 4, 3), np.float32), 0.5)
    with pytest.raises(ValueError, match="uint8"):
        perturb.resize_to_height(np.zeros((4, 4), np.uint8), 2)


def test_exposure_scales_light_then_bends_the_curve():
    image = flat((200, 100, 50))
    assert np.array_equal(perturb.adjust_exposure(image), image)
    assert perturb.adjust_exposure(image) is not image
    halved = perturb.adjust_exposure(image, gain=0.5)
    assert tuple(halved[0, 0]) == (100, 50, 25)
    darker = perturb.adjust_exposure(image, gain=0.5, gamma=1.5)
    assert (darker[0, 0] < halved[0, 0]).all()
    assert tuple(perturb.adjust_exposure(image, gain=4.0)[0, 0]) == (255, 255, 200)
    with pytest.raises(ValueError, match="positive"):
        perturb.adjust_exposure(image, gain=0.0)
    with pytest.raises(ValueError, match="positive"):
        perturb.adjust_exposure(image, gamma=-1.0)


def test_noise_is_zero_mean_grain_of_the_asked_size_and_repeatable():
    image = flat((128, 128, 128), (200, 200))
    assert np.array_equal(perturb.add_noise(image, 0.0, np.random.default_rng(0)), image)
    noisy = perturb.add_noise(image, 8.0, np.random.default_rng(1))
    again = perturb.add_noise(image, 8.0, np.random.default_rng(1))
    assert np.array_equal(noisy, again)
    assert abs(noisy.astype(float).mean() - 128) < 0.5
    assert 7.5 < noisy.astype(float).std() < 8.5
    with pytest.raises(ValueError, match="negative"):
        perturb.add_noise(image, -1.0, np.random.default_rng(0))


def test_a_new_court_colour_leaves_the_white_lines_white():
    image = flat((40, 90, 170))
    image[:, :10] = 255
    clay = perturb.shift_colour(image, hue_shift_deg=180.0)
    assert (clay[0, 0] == 255).all()
    red, green, blue = clay[0, 50].astype(int)
    assert red > blue and red > 120
    assert np.array_equal(perturb.shift_colour(image), image)
    grey = perturb.shift_colour(image, saturation=0.0)
    assert np.ptp(grey[0, 50].astype(int)) <= 1
    warm = perturb.shift_colour(image, channel_gains=(1.0, 1.0, 0.5))
    assert warm[0, 50, 2] == 85 and warm[0, 50, 0] == 40
    ball = flat((220, 200, 60))
    banded = perturb.shift_colour(np.concatenate([image, ball]), 170.0, hue_band=(214.0, 40.0))
    assert np.abs(banded[120:].astype(int) - ball).max() <= 3  # the ball keeps its colour
    assert banded[0, 50, 0] > banded[0, 50, 2]  # the blue court does not
    with pytest.raises(ValueError, match="channel gains"):
        perturb.shift_colour(image, channel_gains=(1.0, 1.0))
    with pytest.raises(ValueError, match="channel gains"):
        perturb.shift_colour(image, saturation=-0.1)


def test_a_lower_resolution_keeps_the_aspect_and_an_even_width():
    image = flat(size=(1080, 1920))
    assert perturb.resize_to_height(image, 540).shape == (540, 960, 3)
    assert perturb.resize_to_height(flat(size=(100, 133)), 50).shape[1] % 2 == 0
    same = perturb.resize_to_height(image, 1080)
    assert same.shape == image.shape and same is not image
    assert perturb.resize_to_height(flat(size=(10, 16)), 20).shape == (20, 32, 3)
    with pytest.raises(ValueError, match="at least 2"):
        perturb.resize_to_height(image, 1)


def test_a_moved_camera_moves_the_picture_as_the_ground_truth_says():
    image = dot(60, 50)
    assert np.array_equal(perturb.warp_affine(image), image)
    shifted = perturb.warp_affine(image, dx=7, dy=-4)
    assert np.allclose(centroid(shifted), (67, 46), atol=0.2)
    rolled = perturb.warp_affine(image, dx=3, angle_deg=10, zoom=1.1)
    expected = robustness.affine_matrix((160, 120), 3, 0, 10, 1.1) @ [60, 50, 1]
    assert np.allclose(centroid(rolled), expected[:2], atol=0.5)
    with pytest.raises(ValueError, match="zoom"):
        perturb.warp_affine(image, zoom=0.0)


def test_lens_distortion_bends_off_centre_points_and_leaves_the_centre():
    image = dot(140, 100)
    assert np.array_equal(perturb.distort_lens(image, 0.0), image)
    bent = perturb.distort_lens(image, 0.2)
    expected = robustness.distort_points(np.array([[140.0, 100.0]]), (160, 120), 0.2)[0]
    assert np.allclose(centroid(bent), expected, atol=0.6)
    # Barrel: an off-centre point is drawn nearer the centre.
    centre = np.array([79.5, 59.5])
    assert np.linalg.norm(expected - centre) < np.linalg.norm(np.array([140, 100]) - centre)
    middle = perturb.distort_lens(dot(80, 60), 0.2)
    assert np.allclose(centroid(middle), (80, 60), atol=0.5)
    assert perturb.distort_lens(image, 0.0, 0.1).shape == image.shape


def test_motion_blur_smears_what_moves_and_keeps_what_does_not():
    still = flat((100, 100, 100))
    moving = [still.copy(), still.copy(), still.copy()]
    moving[0][10, 10] = 250
    moving[2][10, 40] = 250
    blended = perturb.temporal_blend(moving)
    assert blended[10, 10, 0] == 150 and blended[10, 40, 0] == 150
    assert blended[60, 60, 0] == 100
    assert np.array_equal(perturb.temporal_blend([still]), still)
    with pytest.raises(ValueError, match="at least one"):
        perturb.temporal_blend([])
    with pytest.raises(ValueError, match="same size"):
        perturb.temporal_blend([still, flat(size=(10, 10))])


def test_a_creeping_camera_drifts_linearly_and_shakes_smoothly():
    assert perturb.camera_path(0.0, 40.0, (30, 20), 0.5) == (0.0, 0.0, 0.0)
    assert perturb.camera_path(40.0, 40.0, (30, 20), 0.5) == (30.0, 20.0, 0.5)
    assert perturb.camera_path(80.0, 40.0, (30, 20)) == (30.0, 20.0, 0.0)
    path = [perturb.camera_path(t / 60, 40.0, shake_px=2.0, seed=3) for t in range(600)]
    xs = np.array([p[0] for p in path])
    assert 0 < np.abs(xs).max() <= 2.0
    assert np.abs(np.diff(xs)).max() < 0.5  # smooth, not frame-to-frame jitter
    assert path == [perturb.camera_path(t / 60, 40.0, shake_px=2.0, seed=3) for t in range(600)]
    with pytest.raises(ValueError, match="duration"):
        perturb.camera_path(1.0, 0.0)


def test_dropped_frames_come_in_separate_runs_inside_the_clip():
    plan = perturb.drop_plan(2400, 25, 12, np.random.default_rng(0), min_frames=4)
    assert len(plan) == 25
    assert all(4 <= b - a + 1 <= 12 for a, b in plan)
    assert plan[0][0] >= 1 and plan[-1][1] <= 2398
    assert all(next_a > b + 1 for (_, b), (next_a, _) in zip(plan, plan[1:]))
    assert perturb.drop_plan(10, 5, 12, np.random.default_rng(0)) == []
    with pytest.raises(ValueError, match="min_frames"):
        perturb.drop_plan(100, 1, 2, np.random.default_rng(0), min_frames=3)


def test_the_drop_plan_becomes_an_ffmpeg_select_expression():
    assert perturb.select_expression([]) == "1"
    assert perturb.select_expression([(3, 5), (9, 9)]) == (
        "not(between(n,3,5)+between(n,9,9))"
    )


def test_a_perturbation_checks_its_own_fields():
    with pytest.raises(ValueError, match="unknown expectation"):
        Perturbation("x", "y", expect=("psychic",))
    with pytest.raises(ValueError, match="blur_frames"):
        Perturbation("x", "y", blur_frames=0)
    with pytest.raises(ValueError, match="name"):
        Perturbation("bad name", "y")


def test_only_pixel_changes_need_frames_through_python():
    assert not perturb.STANDARD_VARIANTS["identity"].needs_frames
    assert not perturb.STANDARD_VARIANTS["res540"].needs_frames
    assert not perturb.STANDARD_VARIANTS["drops"].needs_frames
    for name in ("night", "clay", "blur", "creep", "rotcrop", "fisheye"):
        assert perturb.STANDARD_VARIANTS[name].needs_frames, name
    assert perturb.STANDARD_VARIANTS["creep"].moves_camera
    assert not perturb.STANDARD_VARIANTS["rotcrop"].moves_camera
    assert all(name == p.name for name, p in perturb.STANDARD_VARIANTS.items())


def test_apply_runs_the_camera_s_order_and_resizes_last():
    p = Perturbation("all", "every stage", gain=0.5, noise_sigma=2.0, blur_frames=2,
                     rotate_deg=1.0, distortion_k1=0.05, hue_shift_deg=30.0, height=60)  # fmt: skip
    frames = [flat((90, 120, 200)), flat((110, 120, 200))]
    out = p.apply(frames, 1.0, 10.0, np.random.default_rng(0))
    assert out.shape == (60, 80, 3)
    assert out.mean() < flat((100, 120, 200)).mean()
    plain = Perturbation("plain", "nothing").apply([frames[1]], 0.0, 10.0, None)
    assert np.array_equal(plain, frames[1])
    with pytest.raises(ValueError, match="at least one"):
        p.apply([], 0.0, 10.0, np.random.default_rng(0))


def test_severity_scales_towards_nothing_and_beyond():
    night = perturb.STANDARD_VARIANTS["night"]
    none = night.at_severity(0.0)
    assert none.gain == 1.0 and none.gamma == 1.0 and none.noise_sigma == 0.0
    assert none.channel_gains == (1.0, 1.0, 1.0) and not none.needs_frames
    worse = night.at_severity(2.0)
    assert worse.gain == pytest.approx(0.45**2) and worse.noise_sigma == 16.0
    assert worse.name == "night-s2"
    assert perturb.STANDARD_VARIANTS["creep"].at_severity(0.5).creep_px == (15.0, 10.0)
    assert Perturbation("z", "zero gain", channel_gains=(0.0, 1.0, 1.0)).at_severity(
        0.5
    ).channel_gains == (0.0, 1.0, 1.0)
    assert night.at_severity(1.5).name == "night-s1p5"


def test_the_cv2_rotation_convention_is_the_one_the_ground_truth_uses():
    matrix = cv2.getRotationMatrix2D((79.5, 59.5), 12.0, 0.9)
    assert np.allclose(robustness.affine_matrix((160, 120), 0, 0, 12.0, 0.9)[:2], matrix)
