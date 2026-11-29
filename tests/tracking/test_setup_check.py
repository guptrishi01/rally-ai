"""Tests for the pre-match camera check.

Every court here is synthetic: drawn through a known pinhole camera
(`conftest.render_court`), so the recovered pose and the advice can be
compared with the camera the picture was made with. No footage is used.
"""

from __future__ import annotations

import math
import subprocess

import cv2
import numpy as np
import pytest

from swingvision_import import footage
from tracking import conditions, court, setup_check
from tracking import video as video_stage
from tracking.setup_check import (
    FIX,
    IMPROVE,
    OK,
    SetupCheckConfig,
    SetupCheckError,
    SourceInfo,
)

from .conftest import SIZE, ground_homography, make_camera, render_court

CLIP = SourceInfo("clip", "synthetic", SIZE, SIZE, SIZE, 60.0, False, 1)


def _check(camera, source=CLIP, config=None, **render):
    return setup_check.check_frames([render_court(camera, **render)], source, config)


def _kinds(result, severity=None):
    return [a.kind for a in result.advice if severity is None or a.severity == severity]


@pytest.fixture(scope="module")
def low():
    """A fence-height camera whose far baseline hides behind the tape."""
    return _check(make_camera(height=2.47, back=5.0, aim_y=6.0))


@pytest.fixture(scope="module")
def high():
    """A tall mast far enough back to frame the whole court."""
    return _check(make_camera(height=5.0, back=8.0, aim_y=14.0))


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def test_the_pose_is_recovered_from_the_homography_alone():
    camera = make_camera(height=2.8, back=6.5, lateral=0.9, aim_y=10.0, roll_deg=2.0)

    pose, projection = setup_check.recover_pose(ground_homography(camera), SIZE)

    reach = math.hypot(0.9, 16.5)
    assert pose.height_m == pytest.approx(2.8, abs=1e-6)
    assert pose.setback_m == pytest.approx(6.5, abs=1e-6)
    assert pose.lateral_m == pytest.approx(0.9, abs=1e-6)
    assert pose.tilt_down_deg == pytest.approx(math.degrees(math.atan2(2.8, reach)), abs=1e-4)
    assert pose.yaw_deg == pytest.approx(math.degrees(math.atan2(-0.9, 16.5)), abs=1e-4)
    # make_camera's positive roll lowers the picture's right end.
    assert pose.roll_deg == pytest.approx(-2.0, abs=0.05)
    assert pose.focal_px == pytest.approx(0.68 * SIZE[0], rel=1e-6)
    assert pose.hfov_deg == pytest.approx(2 * math.degrees(math.atan(1 / 1.36)), abs=1e-4)
    assert projection.shape == (3, 4)


def test_a_flipped_homography_gives_the_same_camera():
    homography = ground_homography(make_camera(height=3.0))

    pose, _ = setup_check.recover_pose(-homography, SIZE)

    assert pose.height_m == pytest.approx(3.0, abs=1e-6)
    assert pose.setback_m == pytest.approx(6.0, abs=1e-6)


def test_no_pose_is_invented_when_no_real_camera_fits(monkeypatch):
    assert setup_check.recover_pose(np.eye(3), SIZE) is None
    # A ground homography alone always yields the above-ground camera; the
    # guard is for a projection that puts the lens below the court anyway.
    below = make_camera(height=-3.0, aim_y=30.0)
    monkeypatch.setattr(court, "camera_from_homography", lambda *args: below)
    assert setup_check.recover_pose(ground_homography(below), SIZE) is None


def test_the_height_rule_is_the_similar_triangle_formula():
    # The 3D-printing analysis' table: 1.83 m at the baseline with no margin,
    # 2.45 m at 5 m back with 10 cm.
    assert setup_check.height_needed(0.0, 0.0) == pytest.approx(1.828, abs=1e-3)
    assert setup_check.height_needed(5.0, 0.10) == pytest.approx(2.4546, abs=1e-3)
    assert setup_check.height_needed(6.0, 0.10) > setup_check.height_needed(5.0, 0.10)


def test_the_tape_sags_to_the_centre():
    assert setup_check.tape_top_at(0.0) == pytest.approx(court.NET_HEIGHT_CENTRE_M)
    assert setup_check.tape_top_at(6.399) == pytest.approx(court.NET_HEIGHT_POST_M, abs=1e-3)
    assert setup_check.tape_top_at(-9.0) == pytest.approx(court.NET_HEIGHT_POST_M)


def test_the_tape_zone_height_matches_what_the_detector_bars():
    camera = make_camera(height=3.0)
    homography = ground_homography(camera)
    zone = court.net_tape_zone(homography, SIZE, pad=0.0)
    projection = court.camera_from_homography(homography, SIZE)

    def inside(z):
        x, y = setup_check._project3(projection, np.array([[0.0, court.NET_Y_M, z]]))[0]
        return bool(zone[round(y), round(x)])

    assert inside(setup_check.TAPE_ZONE_TOP_M - 0.01)
    assert not inside(setup_check.TAPE_ZONE_TOP_M + 0.06)


def test_the_tilt_search_puts_the_far_baseline_at_the_target_row():
    config = SetupCheckConfig()
    centre = np.array([0.0, -6.0, 3.5])

    tilt = setup_check.best_tilt(centre, 650.0, SIZE, config)

    far, near = setup_check._rows(setup_check.aimed_camera(centre, 650.0, SIZE, tilt), SIZE)
    assert far == pytest.approx(config.target_far_row, abs=1e-4)
    assert near < config.near_row_max


def test_the_tilt_search_gives_up_headroom_to_keep_the_near_baseline():
    config = SetupCheckConfig()
    centre = np.array([0.0, -0.5, 2.0])  # right behind the baseline

    tilt = setup_check.best_tilt(centre, 650.0, SIZE, config)

    far, near = setup_check._rows(setup_check.aimed_camera(centre, 650.0, SIZE, tilt), SIZE)
    assert near == pytest.approx(config.near_row_max, abs=1e-4)
    assert far < config.target_far_row


# --------------------------------------------------------------------------
# The check on rendered courts
# --------------------------------------------------------------------------


def test_a_low_camera_is_told_how_high_to_go(low):
    assert low.ok and not low.ready
    assert low.far_baseline.found is False
    assert low.pose.height_m == pytest.approx(2.47, abs=0.05)
    assert low.pose.setback_m == pytest.approx(5.0, abs=0.15)
    first = low.advice[0]
    assert (first.kind, first.severity) == ("height", FIX)
    assert f"{low.far_baseline.height_needed_m:.2f} m" in first.text
    assert "Moving further back does not help" in first.text
    assert low.far_baseline.height_needed_m == pytest.approx(
        setup_check.height_needed(low.pose.setback_m, low.far_baseline.margin_m)
    )
    assert "Adjust the camera" in low.headline


def test_the_score_parts_recombine_into_the_measured_score(low):
    parts = low.score_parts
    recombined = 100 * (0.5 * parts["far"] + 0.25 * parts["fit"] + 0.25 * parts["lines"])
    assert recombined == pytest.approx(low.score, abs=0.2)
    assert low.quality["setup_score"] == low.score


def test_predictions_are_labelled_and_improve_with_the_advice(low):
    labels = [p.label for p in low.predictions]
    assert labels[0] == "Re-aimed and levelled only"
    assert labels[1].startswith("Raised to") and labels[2].endswith("in 4K")
    reaimed, raised, uhd = low.predictions
    assert not reaimed.far_visible and raised.far_visible and uhd.far_visible
    assert reaimed.setup_score < raised.setup_score < uhd.setup_score
    assert uhd.record_size == (3840, 2160)
    assert uhd.far_depth_m_per_px == pytest.approx(raised.far_depth_m_per_px / 4, rel=0.01)
    assert all(p.to_dict()["predicted"] is True for p in low.predictions)


def test_the_height_rule_agrees_with_the_detector():
    """The rule is a little conservative: a court rendered just above the
    advised height has its far baseline found; one well below does not."""
    needed = _check(make_camera(height=2.6, back=6.27, aim_y=11.0)).far_baseline.height_needed_m

    above = _check(make_camera(height=needed + 0.05, back=6.27, aim_y=11.0))
    below = _check(make_camera(height=needed - 0.3, back=6.27, aim_y=11.0))

    assert above.far_baseline.found is True
    assert above.far_baseline.zone_clear_px >= SetupCheckConfig().min_far_clear_px
    assert below.far_baseline.found is False
    assert "height" in _kinds(below, FIX) and "height" in _kinds(above, OK)


def test_a_tall_mast_is_ready(high, low):
    assert high.ok and high.ready
    assert high.far_baseline.found is True
    assert high.score > low.score
    assert "height" in _kinds(high, OK)
    assert high.predictions[0].far_visible


def test_an_off_centre_rolled_camera_is_told_to_centre_aim_and_level():
    result = _check(make_camera(height=6.0, lateral=1.5, aim_y=9.0, roll_deg=3.0))

    text = {a.kind: a.text for a in result.advice}
    assert "1.5 m to your left" in text["centre"]
    assert "to the right" in text["aim"]
    assert "left end is high" in text["level"]
    assert "Centred" in result.predictions[-2].label or "centred" in result.predictions[-2].label


def test_a_clip_at_30_fps_in_1080p_is_told_about_4k_and_60_fps(low):
    source = SourceInfo("clip", "c", SIZE, SIZE, SIZE, 30.0, False, 3)
    result = _check(make_camera(height=2.47, back=5.0, aim_y=6.0), source)

    text = {a.kind: a.text for a in result.advice}
    assert "This clip is 30 fps" in text["frame_rate"]
    assert "Record in 4K" in text["resolution"] and "assumed" not in text["resolution"]


def test_a_photo_says_the_recording_mode_is_assumed():
    source = SourceInfo("photo", "p.jpg", SIZE, SIZE, SIZE, None, True, 1)
    result = _check(make_camera(height=2.47, back=5.0, aim_y=6.0), source)

    text = {a.kind: a.text for a in result.advice}
    assert "assumed for a photo" in text["resolution"]
    assert "A photo cannot say" in text["frame_rate"]
    assert any("video mode" in limit for limit in result.limits)


def test_a_4k60_recording_needs_no_resolution_or_frame_rate_advice():
    uhd = (3840, 2160)
    source = SourceInfo("clip", "c", SIZE, SIZE, uhd, 60.0, False, 1)

    result = _check(make_camera(height=6.0), source)

    assert {"resolution", "frame_rate"} <= set(_kinds(result, OK))
    assert all(p.record_size == uhd for p in result.predictions)
    assert not any(p.label.endswith("in 4K") for p in result.predictions)


def test_lighting_remarks_become_advice(monkeypatch):
    monkeypatch.setattr(
        conditions,
        "compare",
        lambda *args: conditions.ConditionsCheck(("footage much darker than usual",), {}, True),
    )

    result = _check(make_camera(height=5.0, back=8.0, aim_y=14.0))

    assert result.conditions == ("footage much darker than usual",)
    assert ("light", IMPROVE, "Footage much darker than usual.") in [
        (a.kind, a.severity, a.text) for a in result.advice
    ]


def test_ready_but_coarse_far_end_says_so_in_the_headline(monkeypatch):
    from tracking import calibrate

    real = calibrate.setup_advice

    def coarse(quality, config=None):
        return calibrate.SetupAdvice(**{**real(quality, config).__dict__, "reshoot": True})

    monkeypatch.setattr(calibrate, "setup_advice", coarse)

    result = _check(make_camera(height=5.0, back=8.0, aim_y=14.0))

    assert result.ready and "Nothing here must change" in result.headline


def test_the_result_serialises_without_the_image(low):
    data = low.to_dict()

    assert data["ok"] is True and data["reason"] is None
    assert data["pose"]["height_m"] == round(low.pose.height_m, 2)
    assert data["far_baseline"]["found"] is False
    assert data["source"]["kind"] == "clip"
    assert "preview" not in data
    assert low.preview_jpeg()[:2] == b"\xff\xd8"
    assert low.preview.shape[1] <= SetupCheckConfig().preview_width


# --------------------------------------------------------------------------
# Advice that depends on framing (built from cameras directly)
# --------------------------------------------------------------------------


def _advise(tilt, height=3.0, back=6.0, size=SIZE, corners_in=True, found=True, reason=None):
    focal = 0.68 * size[0]
    centre = np.array([0.0, -back, height])
    camera = setup_check.aimed_camera(centre, focal, size, tilt)
    pose = setup_check.CameraPose(height, back, 0.0, tilt, 0.0, 0.0, focal, 70.0)
    view = setup_check.FarBaselineView(found, 1.2, 0.914, 30.0, 20.0, 15.0, 0.2, 2.9, 0.25)
    source = SourceInfo("clip", "c", size, size, size, 60.0, False, 1)
    return setup_check._advise(
        source, pose, view, camera, size, corners_in, 0.2, SetupCheckConfig(), reason
    )


def test_a_missed_far_line_in_plain_view_is_not_blamed_on_height():
    advice = {a.kind: a for a in _advise(tilt=12.0, found=False, reason="worn paint")}

    assert advice["far_line"].severity == FIX
    assert "(worn paint)" in advice["far_line"].text
    assert "Height is not the problem" in advice["far_line"].text
    assert advice["height"].severity == OK
    bare = {a.kind: a for a in _advise(tilt=12.0, found=False)}
    assert "did not find it. Height" in bare["far_line"].text


def test_a_near_baseline_off_the_bottom_must_be_fixed():
    advice = _advise(tilt=-5.0)

    assert advice[0].kind == "framing" and advice[0].severity == FIX
    assert "Tilt the phone down" in advice[0].text


def test_a_far_baseline_near_the_top_asks_for_less_tilt():
    advice = {a.kind: a for a in _advise(tilt=26.5)}

    assert advice["tilt"].severity == IMPROVE
    assert advice["tilt"].text.startswith("Tilt the phone up")


def test_a_far_baseline_above_the_frame_must_be_fixed():
    advice = {a.kind: a for a in _advise(tilt=30.0)}

    assert advice["tilt"].severity == FIX
    assert advice["tilt"].text.startswith("Tilt the phone up")


def test_a_lost_near_corner_must_be_fixed():
    advice = _advise(tilt=12.0, corners_in=False)

    assert any("near corner" in a.text and a.severity == FIX for a in advice)


# --------------------------------------------------------------------------
# Abstaining
# --------------------------------------------------------------------------


def test_a_blank_picture_abstains_with_hints_and_no_pose():
    blank = np.full((SIZE[1], SIZE[0], 3), 80, dtype=np.uint8)

    result = setup_check.check_frames([blank], CLIP)

    assert not result.ok and result.pose is None and result.score is None
    assert result.reason.startswith("The court could not be measured")
    hints = " ".join(result.hints)
    assert "blurred" in hints and "Hardly any court-line paint" in hints
    assert result.hints[-1].startswith("Stand behind the middle")
    assert result.to_dict()["advice"] == [] and result.preview is not None


def test_a_dark_court_abstains_as_too_dark_not_blurred():
    dark = (render_court(make_camera()).astype(float) * 0.12).astype(np.uint8)

    result = setup_check.check_frames([dark], CLIP)

    assert not result.ok
    assert result.hints[0].startswith("Too dark")
    assert not any("blurred" in hint for hint in result.hints)


def test_an_upright_picture_abstains():
    upright = np.ascontiguousarray(np.transpose(render_court(make_camera()), (1, 0, 2)))

    result = setup_check.check_frames([upright], CLIP)

    assert not result.ok and "portrait" in result.reason
    assert "Hold the phone sideways" in result.hints[0]


def test_a_court_with_no_possible_camera_abstains(monkeypatch):
    monkeypatch.setattr(setup_check, "recover_pose", lambda *args: None)

    result = _check(make_camera(height=5.0, back=8.0, aim_y=14.0))

    assert not result.ok and "no real camera position fits" in result.reason
    assert result.quality is not None and result.pose is None


def test_the_preview_is_scaled_to_its_width():
    blank = np.full((SIZE[1], SIZE[0], 3), 80, dtype=np.uint8)

    result = setup_check.check_frames([blank], CLIP, SetupCheckConfig(preview_width=480))

    assert result.preview.shape == (270, 480, 3)


def test_no_preview_means_no_jpeg():
    assert setup_check.SetupCheck(reason="x").preview_jpeg() is None


# --------------------------------------------------------------------------
# Reading photos and clips
# --------------------------------------------------------------------------


def _save(tmp_path, name, image):
    path = tmp_path / name
    cv2.imwrite(str(path), image[:, :, ::-1])
    return path


def test_a_4_by_3_photo_is_cropped_to_the_recording_frame(tmp_path):
    image = cv2.resize(render_court(make_camera()), (960, 720))
    config = SetupCheckConfig(record_size=SIZE)

    frames, source = setup_check.load_input(_save(tmp_path, "p.png", image), config)

    assert frames[0].shape == (SIZE[1], SIZE[0], 3)
    assert source.kind == "photo" and source.assumed and source.original_size == (960, 720)
    assert "middle band of the sensor" in source.notes[0]


def test_a_panorama_is_cropped_at_the_sides_and_scaled_down(tmp_path):
    image = np.zeros((600, 2000, 3), dtype=np.uint8)

    frames, source = setup_check.load_input(
        _save(tmp_path, "p.jpg", image), SetupCheckConfig(record_size=SIZE)
    )

    assert frames[0].shape == (SIZE[1], SIZE[0], 3)
    assert source.notes == ("The photo was cropped at the sides to the 960x540 frame's shape.",)


def test_a_small_photo_is_never_stretched(tmp_path):
    image = render_court(make_camera())

    frames, source = setup_check.load_input(
        _save(tmp_path, "p.png", image), SetupCheckConfig(record_size=(1920, 1080))
    )

    assert frames[0].shape == image.shape
    assert source.analysed_size == SIZE and source.record_size == (1920, 1080)
    assert "checked at its own size" in source.notes[0]


def test_a_photo_already_the_right_shape_is_untouched(tmp_path):
    image = render_court(make_camera())

    frames, source = setup_check.load_input(
        _save(tmp_path, "p.png", image), SetupCheckConfig(record_size=SIZE)
    )

    assert source.notes == ()
    assert np.array_equal(frames[0], image)


def test_an_upright_photo_is_passed_through_to_abstain(tmp_path):
    image = np.zeros((900, 500, 3), dtype=np.uint8)

    result = setup_check.check_setup(_save(tmp_path, "p.png", image))

    assert not result.ok and result.source.analysed_size == (500, 900)


def test_unreadable_files_raise(tmp_path):
    with pytest.raises(SetupCheckError, match="no such file"):
        setup_check.load_input(tmp_path / "missing.jpg", SetupCheckConfig())
    heic = tmp_path / "IMG_1.jpg"
    heic.write_bytes(b"not really a jpeg")
    with pytest.raises(SetupCheckError, match="HEIC"):
        setup_check.load_input(heic, SetupCheckConfig())
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(SetupCheckError, match="not a readable photo or video"):
        setup_check.load_input(other, SetupCheckConfig())


@pytest.fixture(scope="module")
def court_clip(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clip")
    still = folder / "court.png"
    cv2.imwrite(str(still), render_court(make_camera(height=2.47, back=5.0, aim_y=6.0))[:, :, ::-1])
    clip = folder / "court.mp4"
    subprocess.run(
        [
            footage.ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(still),
            "-t",
            "2",
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "12",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )
    return clip


def test_a_clip_is_sampled_blended_and_checked(court_clip):
    config = SetupCheckConfig(clip_frames=3)

    result = setup_check.check_setup(court_clip, config)

    assert result.ok and result.source.kind == "clip" and result.source.frames == 3
    assert result.source.record_fps == pytest.approx(30.0)
    assert not result.source.assumed
    assert result.far_baseline.found is False
    assert "This clip is 30 fps" in {a.kind: a.text for a in result.advice}["frame_rate"]


def test_a_clip_with_undecodable_moments_says_so(court_clip, monkeypatch):
    real = video_stage.frame_at
    calls = []

    def flaky(path, moment, *args, **kwargs):
        calls.append(moment)
        if len(calls) == 1:
            raise video_stage.VideoUnreadableError("gone")
        return real(path, moment, *args, **kwargs)

    monkeypatch.setattr(video_stage, "frame_at", flaky)

    frames, source = setup_check.load_input(court_clip, SetupCheckConfig(clip_frames=2))

    assert len(frames) == 1 and source.frames == 1
    assert "1 of 2 sampled frames could not be decoded" in source.notes[0]


def test_a_clip_with_no_decodable_frame_raises(court_clip, monkeypatch):
    def broken(*args, **kwargs):
        raise video_stage.VideoUnreadableError("gone")

    monkeypatch.setattr(video_stage, "frame_at", broken)

    with pytest.raises(SetupCheckError, match="no frame could be decoded"):
        setup_check.load_input(court_clip, SetupCheckConfig(clip_frames=2))


def test_recording_modes_are_named():
    base = SetupCheckConfig()

    assert setup_check.with_record_mode(base, None) is base
    assert setup_check.with_record_mode(base, "4K60").record_size == (3840, 2160)
    assert setup_check.with_record_mode(base, "1080p30").record_fps == 30.0
    with pytest.raises(ValueError, match="Unknown recording mode"):
        setup_check.with_record_mode(base, "8k120")
