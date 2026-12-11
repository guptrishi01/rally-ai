"""Tests for scoring the robustness bench: ground truth, warnings and verdicts."""

from __future__ import annotations

import numpy as np
import pytest

from tracking import perturb, robustness
from tracking.court import court_template, project
from tracking.perturb import Perturbation
from tracking.robustness import BenchThresholds, CalibrationError, Measures, Warnings

SIZE = (1920, 1080)
# Court metres -> pixels for a plausible camera behind the near baseline.
H = np.array([[60.0, -8.0, 960.0], [0.0, -25.0, 1000.0], [0.0, -0.035, 1.0]])
IDENTITY = Perturbation("identity", "no change")


def test_the_affine_ground_truth_is_the_identity_when_nothing_moves():
    assert np.allclose(robustness.affine_matrix(SIZE, 0, 0, 0, 1.0), np.eye(3))
    shifted = robustness.affine_matrix(SIZE, 5, -3, 0, 1.0)
    assert np.allclose(shifted @ [10, 20, 1], [15, 17, 1])


def test_distorted_points_round_trip_through_the_sampling_model():
    points = np.array([[100.0, 80.0], [959.5, 539.5], [1800.0, 1000.0]])
    drawn = robustness.distort_points(points, SIZE, 0.12)
    centre = np.array([959.5, 539.5])
    norm = np.hypot(*centre)
    offset = (drawn - centre) / norm
    r2 = (offset**2).sum(axis=1, keepdims=True)
    assert np.allclose(centre + offset * (1 + 0.12 * r2) * norm, points, atol=1e-6)
    assert np.allclose(drawn[1], centre)
    assert np.array_equal(robustness.distort_points(points, SIZE, 0.0), points)


def test_output_size_matches_the_resize():
    assert robustness.output_size(IDENTITY, SIZE) == SIZE
    assert robustness.output_size(Perturbation("a", "b", height=540), SIZE) == (960, 540)
    assert robustness.output_size(Perturbation("a", "b", height=1080), SIZE) == SIZE


def test_true_points_follow_the_perturbation_s_geometry():
    marks = np.array(list(court_template().keypoints.values()))
    assert np.allclose(
        robustness.true_image_points(H, marks, IDENTITY, 0.0, 40.0, SIZE), project(H, marks)
    )
    half = robustness.true_image_points(
        H, marks, Perturbation("r", "r", height=540), 0.0, 40.0, SIZE
    )
    assert np.allclose(half, (project(H, marks) + 0.5) * 0.5 - 0.5)
    creep = Perturbation("c", "c", creep_px=(30.0, 20.0))
    at_end = robustness.true_image_points(H, marks, creep, 40.0, 40.0, SIZE)
    assert np.allclose(at_end - project(H, marks), (30.0, 20.0))


def test_a_calibration_is_scored_against_the_true_court_in_source_pixels():
    exact = robustness.calibration_error(H, H, IDENTITY, 0.0, 40.0, SIZE)
    assert exact.max_px == pytest.approx(0.0, abs=1e-9)
    assert exact.keypoints >= 4
    moved = np.array([[1, 0, 4.0], [0, 1, 3.0], [0, 0, 1]]) @ H
    off = robustness.calibration_error(moved, H, IDENTITY, 0.0, 40.0, SIZE)
    assert off.median_px == pytest.approx(5.0) and off.max_source_px == pytest.approx(5.0)
    small = Perturbation("r", "r", height=540)
    scaled = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]]) @ moved
    half = robustness.calibration_error(scaled, H, small, 0.0, 40.0, SIZE)
    # 2.5 output pixels at 540p are 5 pixels of the 1080p source.
    assert half.max_px == pytest.approx(2.5, abs=0.01)
    assert half.max_source_px == pytest.approx(5.0, abs=0.02)
    assert half.to_dict()["max_source_px"] == round(half.max_source_px, 2)
    far_away = np.array([[1, 0, 1e5], [0, 1, 0], [0, 0, 1]]) @ H
    assert robustness.calibration_error(H, far_away, IDENTITY, 0.0, 40.0, SIZE) is None


def record(notes=(), setup=None, retraining=None):
    """A staged match as the bench reads it."""
    return {
        "import_notes": list(notes),
        "tracking": {
            "camera_setup": setup or {"score": 66.9, "rating": "fair", "consequences": []},
            "retraining": retraining or {"compared": True, "conditions": [], "measures": {}},
        },
    }


def test_a_run_that_staged_nothing_says_whether_calibration_abstained():
    abstained = robustness.read_warnings(None, "error: Court calibration abstained at 0.0s: ...")
    assert not abstained.staged and abstained.calibration_abstained
    assert abstained.fired() == {perturb.EXPECT_ABSTAIN}
    crashed = robustness.read_warnings(None, "Traceback ...")
    assert not crashed.staged and not crashed.calibration_abstained
    assert robustness.read_warnings(None).fired() == set()


def test_every_warning_category_is_read_from_the_staged_match():
    quiet = robustness.read_warnings(record())
    assert quiet.staged and quiet.fired() == set() and quiet.setup_rating == "fair"
    loud = robustness.read_warnings(
        record(
            notes=[
                "Ball tracking was weak here: a position for 40% of frames.",
                "Ball tracking was weak on 1 of 2 points.",
                "The court moved in the picture by up to 25px from where it was first calibrated.",
                "The recording drops frames: 67 gap(s) longer than 0.10s.",
                "The recording has no sound, so hits were timed from the picture alone.",
                "UNDETERMINED - who won 3 of 5 points.",
                "UNDETERMINED - whether 1 of those groups were points.",
                "Low confidence: 7 of 20 strokes could not be named.",
            ],
            setup={
                "score": 40.0,
                "rating": "poor",
                "consequences": ["The court lines fit loosely (3.4 px median), so ..."],
            },
            retraining={
                "compared": True,
                "recommended": True,
                "weak_tracking": False,
                "conditions": [
                    "footage much darker than the conditions the ball detector was tuned on",
                    "a court colour unlike the reference's (RGB 1, 2, 3 against 4, 5, 6)",
                    "footage recorded at 960x540, lower than the 1920x1080 the ball detector was "
                    "tuned on - the ball covers fewer pixels",
                    "footage recorded at 30 frames per second, fewer than the 60 the ball "
                    "detector was tuned on",
                ],
                "measures": {"brightness": 50.0, "chroma_distance": 0.2, "rally_coverage": 0.4},
            },
        )
    )
    assert loud.fired() == {
        perturb.EXPECT_WEAK_BALL,
        perturb.EXPECT_DRIFT,
        perturb.EXPECT_FRAME_DROPS,
        perturb.EXPECT_NO_AUDIO,
        perturb.EXPECT_LOOSE_FIT,
        perturb.EXPECT_DARK,
        perturb.EXPECT_COLOUR,
        perturb.EXPECT_LOW_RES,
        perturb.EXPECT_LOW_FPS,
        "setup_poor",
    }
    assert loud.undetermined == 2 and loud.unclear_strokes == 7
    assert loud.brightness == 50.0 and loud.rally_coverage == 0.4
    assert loud.retraining_recommended and not loud.conditions_bright
    assert loud.to_dict()["fired"] == sorted(loud.fired())
    bright = robustness.read_warnings(
        record(retraining={"conditions": ["footage much brighter than ..."], "weak_tracking": True})
    )
    assert bright.conditions_bright and bright.weak_ball and not bright.conditions_compared
    vfr = robustness.read_warnings(record(notes=["clip.mp4 drops frames now and then; ..."]))
    assert not vfr.frame_drops
    some = robustness.read_warnings(record(notes=["Ball tracking was weak on 1 of 2 points."]))
    assert not some.weak_ball
    lost = robustness.read_warnings(record(notes=["No point was found although 6 hit(s) were"]))
    assert lost.weak_ball


def measures(recall=(10, 10), precision=(10, 10), ends=None, points=(4, 4), calibration=None):
    """Measures with sensible defaults."""
    return Measures(
        shot_recall=recall,
        shot_precision=precision,
        recall_by_end=ends or {"near": (5, 5), "far": (5, 5)},
        points_one_to_one=points,
        calibration=calibration,
    )


def test_a_run_that_held_up_and_said_nothing_has_held():
    verdict = robustness.judge(IDENTITY, measures(), Warnings(staged=True), baseline_shots=10)
    assert verdict.status == "held" and not verdict.degraded and not verdict.silent


def test_degradation_without_any_warning_is_silent():
    verdict = robustness.judge(
        IDENTITY,
        measures(recall=(5, 10), precision=(5, 7), ends={"far": (1, 5), "near": (4, 5)},
                 points=(1, 4)),  # fmt: skip
        Warnings(staged=True),
        baseline_shots=10,
    )
    assert verdict.status == "silent"
    assert verdict.silent == verdict.degraded
    assert any("far-end recall 20%" in d for d in verdict.degraded)
    assert any("points one-to-one 25%" in d for d in verdict.degraded)
    assert verdict.to_dict()["status"] == "silent"


def test_degradation_with_a_warning_is_degraded_but_said():
    verdict = robustness.judge(
        IDENTITY, measures(recall=(5, 10)), Warnings(staged=True, weak_ball=True), baseline_shots=10
    )
    assert verdict.status == "degraded-said" and verdict.fired == ("weak_ball",)


def test_a_warning_the_unperturbed_run_also_raised_does_not_count_as_saying_so():
    base = Warnings(staged=True, setup_rating="poor")
    verdict = robustness.judge(
        IDENTITY,
        measures(recall=(5, 10)),
        Warnings(staged=True, setup_rating="poor"),
        baseline_shots=10,
        baseline=base,
    )
    assert verdict.status == "silent"


def test_an_expected_warning_that_never_came_is_reported_even_when_the_run_held():
    night = perturb.STANDARD_VARIANTS["night"]
    verdict = robustness.judge(night, measures(), Warnings(staged=True), baseline_shots=10)
    assert verdict.status == "missing-warning"
    assert verdict.missing_expected == (perturb.EXPECT_DARK,)


def test_a_calibration_that_abstains_has_said_so():
    fisheye = perturb.STANDARD_VARIANTS["fisheye"]
    verdict = robustness.judge(
        fisheye, Measures(), Warnings(staged=False, calibration_abstained=True)
    )
    assert verdict.degraded == ("staged nothing",)
    assert verdict.status == "degraded-said" and not verdict.missing_expected
    crashed = robustness.judge(IDENTITY, Measures(), Warnings(staged=False))
    assert crashed.status == "silent"


def test_small_samples_and_a_court_off_by_more_than_the_drift_limit():
    few = robustness.judge(
        IDENTITY, measures(recall=(1, 3), precision=(1, 3)), Warnings(staged=True), baseline_shots=3
    )
    assert not few.degraded
    off = CalibrationError(20, 4.0, 9.0, 4.0, 9.0)
    verdict = robustness.judge(
        IDENTITY,
        measures(calibration=off),
        Warnings(staged=True, setup_rating="poor"),
        BenchThresholds(),
        10,
    )
    assert verdict.degraded == ("court off by up to 9px",) and verdict.status == "degraded-said"
    assert measures(calibration=off).to_dict()["calibration"]["max_px"] == 9.0
    assert Measures().to_dict()["calibration"] is None


def test_evaluate_output_is_read_back_into_measures():
    assert robustness.ratio_pair(None) is None
    assert robustness.ratio_pair({"hits": 3, "total": 4, "value": 0.75}) == (3, 4)
    groups = robustness.tally_groups(
        [("one_to_one", [0], [0]), ("missed", [1], []), ("one_to_one", [2], [1]),
         ("extra", [], [2])]  # fmt: skip
    )
    assert groups == {"one_to_one": [2, 2, 2], "missed": [1, 1, 0], "extra": [1, 0, 1]}
    shots = {
        "shot_recall": {"hits": 8, "total": 10},
        "shot_precision": {"hits": 8, "total": 9},
        "recall_by_side": {"near": {"hits": 5, "total": 5}, "far": {"hits": 3, "total": 5},
                           "unknown": None},  # fmt: skip
        "precision_by_side": {"near": {"hits": 5, "total": 6}},
        "serve_recall": {"hits": 2, "total": 2},
    }
    built = robustness.measures_from(shots, groups)
    assert built.shot_recall == (8, 10) and built.recall_by_end == {"near": (5, 5), "far": (3, 5)}
    assert built.points_one_to_one == (2, 3) and built.serve_recall == (2, 2)
    assert robustness.measures_from(None, None).points_one_to_one is None
    assert robustness.measures_from(None, {"missed": [1, 2, 0]}).points_one_to_one == (0, 2)
    assert robustness._share(None) is None and robustness._share((0, 0)) is None


def test_smeared_footage_is_read_from_the_conditions():
    smeared = robustness.read_warnings(
        record(
            retraining={
                "compared": True,
                "conditions": [
                    "moving things smeared from frame to frame, unlike the footage the ball "
                    "detector was tuned on: crispness 0.40 against a median of 1.39"
                ],
                "measures": {"crispness": 0.4},
            }
        )
    )
    assert smeared.fired() == {perturb.EXPECT_SMEAR} and smeared.crispness == 0.4
    blur = perturb.STANDARD_VARIANTS["blur"]
    assert robustness.judge(blur, measures(), smeared, baseline_shots=10).status == "held"
    assert robustness.judge(blur, measures(), Warnings(staged=True)).missing_expected == (
        perturb.EXPECT_SMEAR,
    )


def test_a_warning_the_baseline_earned_by_its_own_loss_still_counts():
    base = Warnings(staged=True, weak_ball=True)
    worse = measures(recall=(5, 10))
    inherited = robustness.judge(
        IDENTITY, worse, Warnings(staged=True, weak_ball=True), baseline_shots=10,
        baseline=base, baseline_said=("weak_ball",),
    )  # fmt: skip
    assert inherited.status == "degraded-said" and inherited.told == ("weak_ball",)
    # Raised by a baseline that held, the same warning tells nothing.
    unearned = robustness.judge(
        IDENTITY, worse, Warnings(staged=True, weak_ball=True), baseline_shots=10, baseline=base
    )
    assert unearned.status == "silent" and unearned.told == ()


def test_one_point_is_not_a_rate():
    one = robustness.judge(
        IDENTITY, measures(points=(0, 1)), Warnings(staged=True), baseline_shots=10
    )
    assert one.status == "held"
    two = robustness.judge(
        IDENTITY, measures(points=(0, 2)), Warnings(staged=True), baseline_shots=10
    )
    assert two.degraded == ("points one-to-one 0%",)


def test_shots_found_but_mistimed_are_degraded():
    timed = robustness.measures_from(
        {"shot_recall": {"hits": 14, "total": 17}},
        None,
        timed={"shot_recall": {"hits": 5, "total": 17}},
    )
    assert timed.timed_recall == (5, 17)
    verdict = robustness.judge(IDENTITY, timed, Warnings(staged=True), baseline_shots=17)
    assert verdict.degraded == ("timed recall 29%",)
    assert robustness.measures_from({}, None).timed_recall is None
