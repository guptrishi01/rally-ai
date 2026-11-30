"""Tests for track_match's --stroke-classifier hook. No model file, no tracking."""

from __future__ import annotations

import pytest

from scripts import track_match
from tracking import models, stroke_model

BASE = ["v.mp4", "--host", "Tamsin", "--guest", "Alex", "--host-starts", "far", "--result", "W"]


def test_by_default_the_hybrid_is_asked_for_and_falls_back_to_the_rules(capsys):
    pipeline = track_match.build_pipeline(track_match.build_parser().parse_args(BASE))

    assert pipeline.stages.stroke_classifier is None
    assert "named by the rules" in capsys.readouterr().out


def test_rules_asked_for_by_name_build_no_classifier(capsys):
    args = track_match.build_parser().parse_args([*BASE, "--stroke-classifier", "rules"])

    assert track_match.build_pipeline(args).stages.stroke_classifier is None
    # Nothing about strokes is printed (the ball detector's own fallback line may be).
    assert "stroke" not in capsys.readouterr().out.lower()


def test_a_named_learned_classifier_without_its_model_is_an_error():
    args = track_match.build_parser().parse_args([*BASE, "--stroke-classifier", "learned"])

    with pytest.raises(models.WeightsMissingError):
        track_match.build_pipeline(args)


def test_the_classifier_built_is_handed_to_the_pipeline(monkeypatch):
    seen = {}

    def built(choice, strokes, models_config, explicit):
        seen.update(classifier=choice.classifier, explicit=explicit)
        return "the-classifier", None

    monkeypatch.setattr(stroke_model, "classifier_for_run", built)
    args = track_match.build_parser().parse_args([*BASE, "--stroke-classifier", "hybrid"])

    assert track_match.build_pipeline(args).stages.stroke_classifier == "the-classifier"
    assert seen == {"classifier": "hybrid", "explicit": True}
