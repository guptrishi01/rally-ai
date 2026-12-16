"""Tests for the learned stroke classifier, its training and the hybrid.

Every feature vector and model here is synthetic: no checkpoint, no
export, no real model file, no torch.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tracking import models
from tracking import stroke_model as sm
from tracking.config import ModelConfig, StrokeConfig, StrokeModelConfig
from tracking.provenance import Provenance, Tagged
from tracking.strokes import BallPath, PoseSample, StrokeLabel

from .test_strokes import FAR_BOX, context, hit, pose, sampled

F = {name: k for k, name in enumerate(sm.FEATURES)}


def feature(vector, name):
    return vector[F[name]]


# ----------------------------------------------------------------- features


def test_a_bare_context_gives_zeros_and_unset_flags():
    bare = context(hit(position=None, image_xy=None), box=None, rival_quiet_before=float("inf"))

    vector = sm.stroke_features(bare)

    assert vector.shape == (len(sm.FEATURES),)
    for flag in ("position_known", "box_known", "ball_known", "pose_known", "path_in_known",
                 "bounce_known", "speed_known", "direction_known", "audio_heard"):
        assert feature(vector, flag) == 0.0
    assert feature(vector, "rival_never_hit") == 1.0
    assert feature(vector, "rival_quiet_log") == pytest.approx(np.log1p(60.0))


def test_position_and_ball_are_read_in_the_hitters_own_frame():
    near = sm.stroke_features(context(hit(position=(1.0, -0.5), image_xy=(500.0, 330.0))))
    far_hit = hit(side="far", position=(1.0, 24.0), image_xy=(480.0, 170.0))
    far = sm.stroke_features(context(far_hit, box=FAR_BOX))
    lefty = sm.stroke_features(
        context(hit(position=(1.0, -0.5), image_xy=(500.0, 330.0)), handedness="left")
    )

    # Ball to the picture's right of a near right-hander: the forehand side.
    assert feature(near, "ball_dx_forehand") > 0 and feature(near, "contact_seen") == 1.0
    assert feature(near, "depth_behind_baseline") == pytest.approx(0.5)
    assert feature(near, "lateral_forehand") == pytest.approx(1.0)
    # The far player faces the camera: the picture's right is their left.
    assert feature(far, "ball_dx_forehand") < 0 and feature(far, "far_end") == 1.0
    assert feature(far, "depth_behind_baseline") == pytest.approx(24.0 - 23.77)
    assert feature(lefty, "ball_dx_forehand") == pytest.approx(-feature(near, "ball_dx_forehand"))


def test_an_inferred_hit_keeps_the_ball_but_not_as_a_seen_contact():
    vector = sm.stroke_features(context(hit(provenance=Provenance.INFERRED, audio_strength=0.7)))

    assert feature(vector, "ball_known") == 1.0 and feature(vector, "contact_seen") == 0.0
    assert feature(vector, "hit_inferred") == 1.0
    assert feature(vector, "audio_heard") == 1.0 and feature(vector, "audio_strength") == 0.7


def test_pose_features_read_the_swing_before_contact_and_the_follow_through_after():
    before = sampled(pose(wrist=(0.3, 0.5)), pose(wrist=(0.25, 0.5)), at=9.9)
    after = (PoseSample(10.1, pose(wrist=(-0.3, 0.5))),)
    vector = sm.stroke_features(context(poses=before + after))

    assert feature(vector, "pose_known") == 1.0
    assert feature(vector, "pose_samples") == pytest.approx(3 / 6)
    assert feature(vector, "wrist_side_before") > 0 > feature(vector, "wrist_side_after")
    assert feature(vector, "wrists_apart") > 0
    # The spare wrist sits at the body's centre in the hand-made figure.
    assert feature(vector, "off_wrist_side_before") == pytest.approx(0.0, abs=1e-9)


def test_an_overhead_wrist_is_measured_and_unsure_poses_are_ignored():
    high = sm.stroke_features(context(poses=sampled(pose(wrist=(0.1, -0.2), nose=0.1))))
    unsure = sm.stroke_features(context(poses=sampled(pose(wrist_sure=0.1))))
    no_hips = sm.stroke_features(context(poses=sampled(pose(hips=0.1))))

    assert feature(high, "wrist_height_max") > 0
    assert feature(high, "wrist_height_contact") == feature(high, "wrist_height_max")
    assert feature(unsure, "pose_known") == 0.0
    assert feature(no_hips, "pose_known") == 1.0
    assert sm.stroke_features(context(box=None, poses=sampled(pose())))[F["pose_known"]] == 0


def test_the_ball_path_gives_velocity_in_and_out_of_the_hit():
    times = np.array([-0.4, -0.2, 0.2, 0.4])
    xy = np.array([[400.0, 100.0], [424.0, 148.0], [500.0, 300.0], [500.0, 252.0]])
    vector = sm.stroke_features(context(ball_path=BallPath(times, xy)))
    one_point = sm.stroke_features(context(ball_path=BallPath(np.array([0.3]), xy[:1])))
    flat = sm.stroke_features(context(ball_path=BallPath(np.zeros(3) - 0.1, xy[:3])))

    # 120 px/s right and 240 px/s down over a 240 px box, before contact.
    assert feature(vector, "path_in_dx") == pytest.approx(0.5)
    assert feature(vector, "path_in_dy") == pytest.approx(1.0)
    assert feature(vector, "path_out_dx") == pytest.approx(0.0)
    assert feature(vector, "path_out_dy") == pytest.approx(-1.0)
    assert feature(one_point, "path_out_known") == 0.0
    assert feature(flat, "path_in_speed") == 0.0
    no_box = sm.stroke_features(context(box=None, ball_path=BallPath(times, xy)))
    assert feature(no_box, "path_in_dx") == pytest.approx(1.2)


def test_the_shot_gives_bounce_speed_and_direction():
    shot = SimpleNamespace(
        bounce=SimpleNamespace(court_xy=(-2.0, 20.0)),
        speed_mph=Tagged(80.0, Provenance.MEASURED),
        direction=Tagged("cross court", Provenance.MEASURED),
    )
    vector = sm.stroke_features(context(shot=shot))
    empty = SimpleNamespace(bounce=None, speed_mph=None, direction=None)

    assert feature(vector, "bounce_lateral_forehand") == pytest.approx(-2.0)
    assert feature(vector, "bounce_travel_forehand") == pytest.approx(-3.0)
    assert feature(vector, "bounce_depth") == pytest.approx(20.0 - 11.885)
    assert feature(vector, "speed") == pytest.approx(0.8)
    assert feature(vector, "direction_cross") == 1.0
    assert feature(sm.stroke_features(context(shot=empty)), "bounce_known") == 0.0


def test_a_feature_matrix_stacks_vectors_and_is_empty_for_nothing():
    assert sm.feature_matrix([]).shape == (0, len(sm.FEATURES))
    assert sm.feature_matrix([context(), context()]).shape == (2, len(sm.FEATURES))


# -------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("stroke", "expected"),
    [
        ("Serve", "Serve"),
        ("Forehand", "Forehand"),
        ("Forehand Volley", "Forehand"),
        ("Backhand Volley", "Backhand"),
        ("Overhead", None),
        ("Feed", None),
        (None, None),
    ],
)
def test_reference_strokes_map_onto_the_three_learned_classes(stroke, expected):
    assert sm.training_class(stroke) == expected


def test_hits_pair_with_reference_rows_closest_first_and_serves_get_more_slack():
    contexts = [context(hit(pts=t), index=k) for k, t in enumerate((12.0, 10.0, 14.0))]
    row = lambda t, stroke, role="rally": SimpleNamespace(  # noqa: E731
        video_time=t, stroke=stroke, shot_type=role
    )
    rows = [
        row(8.05, "Forehand"),  # 10.04 on the video clock
        row(9.75, "Serve", "first_serve"),  # 11.74: 0.26 from the 12.0 hit
        row(11.5, "Backhand"),  # 13.49: too far from anything
        row(None, "Backhand"),
    ]

    pairs = sm.pair_reference(contexts, rows, clock_offset=1.99)

    assert [(k, r.stroke) for k, r in pairs] == [(1, "Forehand"), (0, "Serve")]
    assert sm.pair_reference(contexts, rows[:1], 1.99, serve_tolerance=0.3) == [(1, rows[0])]


# --------------------------------------------------------------------- model


def synthetic(count=150, seed=0):
    """Three linearly separable classes in a four-feature space."""
    rng = np.random.default_rng(seed)
    targets = np.arange(count) % 3
    centres = np.array([[3, 0, 0, 1], [0, 3, 0, 1], [0, 0, 3, 1]], dtype=float)
    return centres[targets] + rng.normal(0, 0.7, (count, 4)), targets


def test_logistic_regression_separates_separable_classes():
    features, targets = synthetic()

    mean, scale, weights, bias = sm.fit_logistic(features, targets, 3, l2=1.0)
    prob = sm.softmax(((features - mean) / scale) @ weights.T + bias)

    assert (prob.argmax(axis=1) == targets).mean() > 0.95
    assert prob.sum(axis=1) == pytest.approx(np.ones(len(targets)))
    assert scale[3] > 0  # the near-constant column keeps a usable scale
    with pytest.raises(ValueError, match="No examples"):
        sm.fit_logistic(np.zeros((0, 4)), np.zeros(0, dtype=int), 3, 1.0)


def test_a_constant_column_gets_unit_scale_and_newton_stops_when_it_cannot_improve():
    features = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]])
    targets = np.array([0, 0, 1, 1])

    mean, scale, *_ = sm.fit_logistic(features, targets, 2, l2=1.0)
    _, _, stuck, _ = sm.fit_logistic(features, targets, 2, l2=1.0, iterations=0)

    assert scale[1] == 1.0
    assert np.all(stuck == 0)


def test_the_line_search_halves_a_step_and_gives_up_when_nothing_helps():
    bowl = lambda theta: float((theta**2).sum())  # noqa: E731
    start = np.array([1.0])

    trial, value = sm.line_search(bowl, start, np.array([3.0]), bowl(start))
    assert trial == pytest.approx([-0.5]) and value == pytest.approx(0.25)
    assert sm.line_search(bowl, np.zeros(1), np.array([1.0]), -1.0) is None


def test_a_fit_whose_step_cannot_improve_stops_where_it_is(monkeypatch):
    monkeypatch.setattr(sm, "line_search", lambda *args: None)
    features, targets = synthetic(30)

    *_, weights, bias = sm.fit_logistic(features, targets, 3, l2=1.0)

    assert np.all(weights == 0) and np.all(bias == 0)


def test_temperature_scaling_softens_overconfident_logits():
    targets = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    logits = np.array([[10.0, 0.0]] * 8)  # always says class 0, right half the time

    assert sm.fit_temperature(logits, targets) > 5
    assert sm.fit_temperature(np.zeros((0, 2)), np.zeros(0, dtype=int)) == 1.0


def test_blocked_folds_are_contiguous_and_cover_everything():
    folds = sm.blocked_folds(10, 3)

    assert [list(block) for block in folds] == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert len(sm.blocked_folds(2, 5)) == 2


def test_the_threshold_is_the_lowest_floor_reaching_the_target_agreement():
    confident = np.tile([[0.9, 0.05, 0.05]], (30, 1))
    unsure = np.tile([[0.5, 0.25, 0.25]], (30, 1))
    prob = np.vstack([confident, unsure])
    targets = np.array([0] * 30 + [1] * 30)

    assert sm.choose_threshold(prob, targets, 0.95) == pytest.approx(0.51)
    # Unreachable: the best agreement seen wins.
    assert sm.choose_threshold(prob, np.ones(60, dtype=int), 0.95) == pytest.approx(0.34)
    # Too few strokes named at any floor: the default.
    assert sm.choose_threshold(prob[:5], targets[:5], 0.95, least=20) == pytest.approx(0.99)


def trained(threshold=None):
    """A model fitted on synthetic data, widened to the real feature list."""
    features, targets = synthetic()
    wide = np.zeros((len(targets), len(sm.FEATURES)))
    wide[:, : features.shape[1]] = features
    model = sm.train_stroke_model(wide, targets, StrokeModelConfig(folds=3), meta={"why": "test"})
    if threshold is not None:
        model.threshold = threshold
    return model


def test_training_calibrates_thresholds_and_records_how():
    model = trained()

    assert model.classes == sm.CLASSES and model.features == sm.FEATURES
    assert 0.1 <= model.temperature <= 10 and 0.34 <= model.threshold <= 0.99
    assert model.meta == {"why": "test", "l2": 1.0, "folds": 3}
    assert model.source == "stroke-learned-v1:stroke-logreg-v2"


def pin(monkeypatch, tmp_path, model, sha=None):
    """Writes the model and registers an entry pinning its checksum."""
    checksum = model.save(tmp_path / "stroke.json")
    spec = models.ModelSpec(
        "stroke-test", "stroke", "numpy", "stroke.json", "test", "first-party",
        checksum if sha is None else sha,
    )
    monkeypatch.setitem(models.REGISTRY, spec.name, spec)
    return ModelConfig(weights_dir=tmp_path), checksum


def test_a_saved_model_loads_back_pinned_and_predicts_the_same(monkeypatch, tmp_path):
    model = trained()
    config, checksum = pin(monkeypatch, tmp_path, model)

    loaded = sm.load_stroke_model("stroke-test", config)

    assert loaded.checksum == checksum
    assert loaded.source.endswith(f"@{checksum[:12]}")
    sample = np.ones((2, len(sm.FEATURES)))
    assert loaded.probabilities(sample) == pytest.approx(model.probabilities(sample), abs=1e-6)


def test_a_model_file_that_is_not_the_pinned_one_is_refused(monkeypatch, tmp_path):
    config, _ = pin(monkeypatch, tmp_path, trained(), sha="0" * 64)

    with pytest.raises(models.WeightsChecksumError):
        sm.load_stroke_model("stroke-test", config)
    unchecked = ModelConfig(weights_dir=tmp_path, verify_checksum=False)
    assert sm.load_stroke_model("stroke-test", unchecked).threshold > 0


def test_missing_unpinned_and_wrong_kind_model_files_are_refused(monkeypatch, tmp_path):
    with pytest.raises(models.WeightsMissingError, match="train_stroke_model"):
        models.stroke_model_path("stroke-logreg-v1", ModelConfig(weights_dir=tmp_path))
    with pytest.raises(models.ModelError, match="not a stroke model"):
        models.stroke_model_path("yolo11n", ModelConfig(weights_dir=tmp_path))
    pin(monkeypatch, tmp_path, trained())
    unpinned = replace(models.REGISTRY["stroke-test"], sha256=None)
    monkeypatch.setitem(models.REGISTRY, "stroke-test", unpinned)
    with pytest.raises(models.WeightsChecksumError, match="pins no SHA-256"):
        models.stroke_model_path("stroke-test", ModelConfig(weights_dir=tmp_path))


def test_the_default_entry_is_pinned_and_lives_outside_the_repository():
    spec = models.STROKE_LOGREG_V2

    assert spec.task == "stroke" and spec.backend == "numpy"
    assert spec.sha256 is not None and len(spec.sha256) == 64
    assert StrokeModelConfig().model == spec.name == "stroke-logreg-v2"
    assert models.REGISTRY[spec.name] is spec


def test_v1_trained_on_a_test_recording_stays_loadable_by_name_only(monkeypatch, tmp_path):
    v1 = models.STROKE_LOGREG

    assert v1.name == "stroke-logreg-v1" and models.REGISTRY[v1.name] is v1
    assert "test recording" in v1.release and v1.sha256 is not None
    assert StrokeModelConfig().model != v1.name
    with pytest.raises(models.WeightsMissingError, match="stroke-logreg-v1"):
        models.stroke_model_path(v1.name, ModelConfig(weights_dir=tmp_path))


def test_load_stroke_model_defaults_to_v2(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(
        sm.models, "stroke_model_path", lambda name, config=None: asked.append(name) or 1 / 0
    )

    with pytest.raises(ZeroDivisionError):
        sm.load_stroke_model()
    assert asked == ["stroke-logreg-v2"]


def test_unreadable_or_mismatched_model_files_are_refused(monkeypatch, tmp_path):
    good = trained().to_dict()
    pin(monkeypatch, tmp_path, trained())
    unchecked = ModelConfig(weights_dir=tmp_path, verify_checksum=False)

    (tmp_path / "stroke.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(sm.StrokeModelError, match="not a readable"):
        sm.load_stroke_model("stroke-test", unchecked)
    with pytest.raises(sm.StrokeModelError, match="format"):
        sm.StrokeModel.from_dict({**good, "format": 99})
    with pytest.raises(sm.StrokeModelError, match="feature list"):
        sm.StrokeModel.from_dict({**good, "features": ["a"]})
    with pytest.raises(sm.StrokeModelError, match="shape"):
        sm.StrokeModel.from_dict({**good, "weights": [[0.0]]})


# --------------------------------------------------------------- classifiers


class Fixed:
    """A model stand-in whose probabilities are set by hand."""

    def __init__(self, prob, threshold=0.6):
        self.prob = np.array(prob, dtype=float)
        self.threshold = threshold
        self.classes = sm.CLASSES
        self.source = "fixed-model"

    def probabilities(self, _features):
        return self.prob[None, :]


def test_the_learned_classifier_names_a_confident_stroke_as_an_inference():
    found = sm.LearnedStrokeClassifier(Fixed([0.1, 0.8, 0.1])).classify(context())

    assert found.stroke.value == "Forehand"
    assert found.stroke.provenance is Provenance.INFERRED
    assert found.stroke.confidence == pytest.approx(0.8)
    assert found.stroke.source == "fixed-model"
    assert "Forehand at 0.80" in found.reason and found.spin is None


def test_the_learned_classifier_abstains_below_its_threshold():
    classifier = sm.LearnedStrokeClassifier(Fixed([0.3, 0.4, 0.3]))
    lowered = sm.LearnedStrokeClassifier(Fixed([0.3, 0.4, 0.3]), threshold=0.35)

    found = classifier.classify(context(poses=sampled(pose())))

    assert found.stroke.value == "unknown" and found.stroke.confidence is None
    assert "below its threshold" in found.reason and found.pose_used
    assert lowered.classify(context()).stroke.value == "Forehand"


def test_a_side_named_at_the_net_with_no_bounce_is_a_volley():
    at_net = context(hit(position=(1.0, 8.0)), bounced_before=False)
    bounced = context(hit(position=(1.0, 8.0)), bounced_before=True)

    volley = sm.LearnedStrokeClassifier(Fixed([0.1, 0.1, 0.8])).classify(at_net)
    ground = sm.LearnedStrokeClassifier(Fixed([0.1, 0.1, 0.8])).classify(bounced)
    serve = sm.LearnedStrokeClassifier(Fixed([0.8, 0.1, 0.1])).classify(at_net)

    assert volley.stroke.value == "Backhand Volley"
    assert volley.stroke.confidence == pytest.approx(0.8 * 0.85)
    assert ground.stroke.value == "Backhand" and serve.stroke.value == "Serve"
    forehand = sm.LearnedStrokeClassifier(Fixed([0.1, 0.8, 0.1])).classify(at_net)
    assert forehand.stroke.value == "Forehand Volley"


class Scripted:
    """A classifier that always gives one stroke."""

    def __init__(self, stroke, name):
        self.stroke, self.name = stroke, name

    def classify(self, ctx):
        sure = None if self.stroke == "unknown" else 0.7
        return StrokeLabel(
            ctx.index, Tagged(self.stroke, Provenance.MEASURED, sure, self.name), None,
            f"{self.name} says {self.stroke}",
        )


def hybrid(rules, learned, policy="groundstrokes"):
    return sm.HybridStrokeClassifier(Scripted(rules, "R"), Scripted(learned, "L"), policy)


@pytest.mark.parametrize(
    ("rules", "learned", "stroke", "source"),
    [
        ("Serve", "Forehand", "Serve", "R"),
        ("Overhead", "Backhand", "Overhead", "R"),
        ("Backhand", "Forehand", "Forehand", "L"),
        ("unknown", "Backhand Volley", "Backhand Volley", "L"),
        ("Forehand", "unknown", "Forehand", "R"),
        ("Forehand", "Serve", "Forehand", "R"),
    ],
)
def test_groundstrokes_keeps_the_rules_serves_and_takes_the_learned_side(
    rules, learned, stroke, source
):
    found = hybrid(rules, learned).classify(context())

    assert (found.stroke.value, found.stroke.source) == (stroke, source)
    assert found.reason.startswith("hybrid")


def test_the_hybrid_stays_unknown_when_neither_is_sure():
    for policy in sm.HYBRID_POLICIES:
        found = hybrid("unknown", "unknown", policy).classify(context())
        assert found.stroke.value == "unknown"
        assert found.stroke.source.startswith("stroke-hybrid-v1")
        assert "neither classifier was sure" in found.reason
    said_serve = hybrid("unknown", "Serve").classify(context())
    assert said_serve.stroke.value == "unknown"


def test_rules_first_and_learned_first_ask_the_other_only_on_abstention():
    assert hybrid("Overhead", "Forehand", "rules_first").classify(context()).stroke.value == (
        "Overhead"
    )
    assert hybrid("Overhead", "Forehand", "learned_first").classify(context()).stroke.value == (
        "Forehand"
    )
    backup = hybrid("unknown", "Backhand", "rules_first").classify(context())
    assert backup.stroke.source == "L" and "abstained" in backup.reason
    with pytest.raises(ValueError, match="hybrid policy"):
        hybrid("Serve", "Serve", "vote")


def test_the_configured_classifier_is_built_from_a_given_model():
    model = trained()

    assert sm.build_stroke_classifier(StrokeModelConfig(classifier="rules")) is None
    learned = sm.build_stroke_classifier(StrokeModelConfig(classifier="learned"), model=model)
    both = sm.build_stroke_classifier(
        StrokeModelConfig(classifier="hybrid", threshold=0.5), StrokeConfig(), model=model
    )
    assert isinstance(learned, sm.LearnedStrokeClassifier)
    assert isinstance(both, sm.HybridStrokeClassifier) and both.policy == "groundstrokes"
    assert both.learned.threshold == 0.5
    assert learned.classify(context()).stroke.source == model.source
    with pytest.raises(ValueError, match="stroke classifier"):
        sm.build_stroke_classifier(StrokeModelConfig(classifier="coin"))


def test_a_run_falls_back_to_the_rules_only_when_the_classifier_was_not_asked_for(tmp_path):
    choice = StrokeModelConfig(classifier="hybrid")
    nowhere = ModelConfig(weights_dir=tmp_path)

    classifier, why = sm.classifier_for_run(choice, None, nowhere, explicit=False)

    assert classifier is None and "named by the rules" in why
    with pytest.raises(models.WeightsMissingError):
        sm.classifier_for_run(choice, None, nowhere, explicit=True)
    assert sm.classifier_for_run(StrokeModelConfig(), None, nowhere) == (None, None)


def test_the_learned_classifier_runs_end_to_end_on_a_real_context():
    found = sm.LearnedStrokeClassifier(trained(threshold=0.0)).classify(context(index=4))

    assert found.index == 4 and found.stroke.value in sm.CLASSES + (
        "Forehand Volley", "Backhand Volley"
    )
    assert sum(sm.LearnedStrokeClassifier(trained()).probabilities(context()).values()) == (
        pytest.approx(1.0)
    )


# ----------------------------------------------------------------- measuring


def test_agreement_counts_abstentions_as_misses_for_recall_only():
    reference = ["serve", "forehand", "forehand", "backhand", None]
    named = ["serve", "forehand", None, "forehand", "backhand"]

    report = sm.agreement_report(reference, named)

    assert (report["shots"], report["abstained"], report["named"], report["agree"]) == (5, 1, 3, 2)
    assert report["agreement"] == pytest.approx(0.667)
    assert report["per_family"]["forehand"] == {
        "reference": 2, "named": 2, "agree": 1, "precision": 0.5, "recall": 0.5
    }
    assert report["confusion"]["forehand->unclear"] == 1
    assert sm.agreement_report([], [])["agreement"] is None


def test_calibration_compares_stated_confidence_with_agreement():
    report = sm.calibration_report([0.9, 0.9, 0.3, 1.0], [True, False, False, True], bins=2)

    assert [b["count"] for b in report["bins"]] == [1, 3]
    assert report["ece"] == pytest.approx(0.25 * 0.3 + 0.75 * abs(0.9333 - 0.6667), abs=1e-3)
    assert report["brier_top_class"] == pytest.approx((0.01 + 0.81 + 0.09 + 0.0) / 4)
    assert sm.calibration_report([], [])["ece"] is None


def test_family_reduces_both_vocabularies():
    assert sm.family("Backhand Volley") == "volley"
    assert sm.family("unknown") is None


def test_the_model_file_is_plain_json(tmp_path):
    path = tmp_path / "m.json"
    trained().save(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["kind"] == "stroke-logistic-regression" and len(data["weights"]) == 3
