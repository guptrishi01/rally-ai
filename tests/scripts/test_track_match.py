"""Tests for the track_match CLI's argument plumbing. Nothing is tracked here."""

from __future__ import annotations

import json
import os

import pytest

from scripts import track_match
from swingvision_import import review
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from tracking.pipeline import (
    CalibrationFailedError,
    ManualKeypoints,
    TrackerPipeline,
    TrackingProgress,
)

BASE = ["--host", "Tamsin", "--guest", "Alex", "--host-starts", "far", "--result", "W"]


class FakePipeline:
    """Records what `ingest` was asked, stages a tiny record, reports progress."""

    def __init__(self, pending_dir, error=None):
        self.pending_dir, self.error = pending_dir, error
        self.calls = []

    def ingest(self, video, setup, **kwargs):
        self.calls.append((video, setup, kwargs))
        if self.error is not None:
            raise self.error
        kwargs["progress"](TrackingProgress("tracking", 4, 1, 0, 600.0, 150.0, 300.0, 900.0, 120.0,
                                            "Chunk 1/4 tracked."))
        point = PointRecord(1, 1, True, True, "ace", needs_review=True)
        record = MatchRecord(
            date=kwargs["date"],
            opponent=kwargs["opponent"],
            result=kwargs["result"],
            sets=[SetRecord(1, 0, 0, points=[point])],
            import_notes=["Staged by the independent tracker from match.mp4."],
            tracking={"source": "assemble-v1", "summary": {}, "attempts": [],
                      "notes": ["Tracked 3 of 4 shots with confidence."]},
        )
        return review.save_pending(record, self.pending_dir)


@pytest.fixture
def video(tmp_path):
    """A file standing in for the recording."""
    path = tmp_path / "match.mp4"
    path.write_bytes(b"not really a video")
    os.utime(path, (1_755_734_400, 1_755_734_400))  # 2025-08-21 (UTC)
    return path


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Replaces the real pipeline with a recorder."""
    pipeline = FakePipeline(tmp_path / "pending")
    monkeypatch.setattr(track_match, "build_pipeline", lambda args: pipeline)
    return pipeline


def test_the_arguments_reach_ingest(video, fake, capsys, tmp_path):
    keypoints = tmp_path / "court.json"
    keypoints.write_text(json.dumps({"near_baseline:left_singles": [1, 2]}))
    status = track_match.main(
        [str(video), *BASE, "--host-hand", "left", "--date", "2026-08-21", "--opponent",
         "Alex B", "--start", "355", "--end", "600", "--force", "--keypoints", str(keypoints),
         "--tracked-identity", "Tamsin", "--player-appearance", "grey shirt",
         "--first-server", "1=me", "--first-server", "2=opponent", "--energy-rating", "4",
         "--mental-rating", "2", "--location", "Club", "--reviewer-note", "cut at 3-2"]
    )
    assert status == 0
    (called_video, setup, kwargs) = fake.calls[0]
    assert called_video == video
    assert (setup.host_name, setup.guest_name, setup.host_player) == ("Tamsin", "Alex", "B")
    assert setup.host_hand == "left" and setup.guest_hand == "right"
    assert kwargs["date"] == "2026-08-21" and kwargs["opponent"] == "Alex B"
    assert (kwargs["start"], kwargs["end"], kwargs["force"]) == (355.0, 600.0, True)
    assert kwargs["keypoints"] == ManualKeypoints({"near_baseline:left_singles": (1.0, 2.0)})
    assert kwargs["tracked_identity"] == "Tamsin"
    assert kwargs["player_appearance"] == "grey shirt"
    assert kwargs["first_server_by_set"] == {1: "me", 2: "opponent"}
    assert (kwargs["energy_rating"], kwargs["mental_rating"]) == (4, 2)
    assert (kwargs["location"], kwargs["reviewer_note"]) == ("Club", "cut at 3-2")
    out = capsys.readouterr().out
    assert "[tracking] 1/4 chunks (2.5 of 10.0 min of video), 120s per video minute" in out
    assert "ETA 0:15:00" in out
    assert "Coverage: Tracked 3 of 4 shots with confidence." in out
    assert "Retraining: not suggested" in out
    assert "1 point(s) need review" in out
    assert "NOTE: Staged by the independent tracker" in out
    assert "scripts/verify_footage.py" in out


def test_without_a_date_the_files_date_is_used_and_said(video, fake, capsys):
    assert track_match.main([str(video), *BASE]) == 0
    (_, _, kwargs) = fake.calls[0]
    assert kwargs["date"].startswith("2025-08-2")
    assert kwargs["opponent"] == "Alex" and kwargs["force"] is False
    assert kwargs["keypoints"] is None and "player_appearance" not in kwargs
    assert kwargs["first_server_by_set"] is None and "energy_rating" not in kwargs
    assert "modification date" in capsys.readouterr().out


def test_a_problem_the_user_can_fix_exits_with_its_message(video, tmp_path, monkeypatch, capsys):
    failing = FakePipeline(tmp_path, CalibrationFailedError("Re-aim the camera."))
    monkeypatch.setattr(track_match, "build_pipeline", lambda args: failing)
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01"])
    assert caught.value.code == 2
    assert "error: Re-aim the camera." in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["WeightsMissingError", "WeightsChecksumError", "ModelError"])
def test_missing_or_mismatched_weights_exit_with_the_message(
    video, tmp_path, monkeypatch, capsys, kind
):
    from tracking import models

    error = getattr(models, kind)("ball-heatmap-v1 expects its trained file at X.")

    def build(_args):
        raise error

    monkeypatch.setattr(track_match, "build_pipeline", build)
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01"])
    assert caught.value.code == 2
    assert "error: ball-heatmap-v1 expects its trained file at X." in capsys.readouterr().err


def test_a_missing_video_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(tmp_path / "nope.mp4"), *BASE])
    assert caught.value.code == 2
    assert "no such video" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [["--resume", "--force"], ["--start", "-3"], ["--end", "soon"], ["--host-starts", "middle"],
     ["--energy-rating", "6"], ["--mental-rating", "x"], ["--first-server", "1=you"],
     ["--first-server", "one=me"]],
)
def test_bad_arguments_are_refused_by_the_parser(video, extra):
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, *extra])
    assert caught.value.code == 2


def test_the_pipeline_is_built_from_the_options(tmp_path):
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--pending-dir", str(tmp_path / "p"), "--work-dir", str(tmp_path / "w"),
         "--chunk-seconds", "60", "--overlap-seconds", "5", "--no-pose"]
    )
    pipeline = track_match.build_pipeline(args)
    assert isinstance(pipeline, TrackerPipeline)
    assert pipeline.import_config.pending_dir == tmp_path / "p"
    assert pipeline.config.pipeline.work_dir == tmp_path / "w"
    assert pipeline.config.pipeline.chunk_seconds == 60.0
    assert pipeline.config.pipeline.overlap_seconds == 5.0
    assert pipeline.stages.use_pose is False
    assert pipeline.config.dead_time.enabled is False
    default = track_match.build_pipeline(track_match.build_parser().parse_args(["v.mp4", *BASE]))
    assert default.stages.use_pose is True and default.config.pipeline.work_dir is None
    skipping = track_match.build_parser().parse_args(["v.mp4", *BASE, "--skip-dead-time"])
    assert track_match.build_pipeline(skipping).config.dead_time.enabled is True


def test_setup_and_retraining_are_printed_plainly_as_information():
    lines = track_match.setup_and_retraining_lines(
        {
            "camera_setup": {
                "headline": "Camera setup score 66/100 (fair): the far end is the weak part.",
                "consequences": ["At the far baseline one pixel covers 0.28 m."],
                "reshoot": True,
            },
            "retraining": {"recommended": True, "note": "Retraining the ball model is suggested."},
        }
    )
    assert lines == [
        "Camera setup: Camera setup score 66/100 (fair): the far end is the weak part.",
        "  At the far baseline one pixel covers 0.28 m.",
        "  Re-shooting from higher up, further back and centred would help most.",
        "Retraining suggested (informational): Retraining the ball model is suggested.",
    ]
    unknown = track_match.setup_and_retraining_lines(
        {"camera_setup": {"headline": "Good.", "reshoot": False}, "retraining": {"compared": False}}
    )
    assert unknown == [
        "Camera setup: Good.",
        "Retraining: could not be judged - no conditions reference is installed "
        "(scripts/measure_conditions.py makes one).",
    ]
    nothing = track_match.setup_and_retraining_lines(
        {"retraining": {"compared": True, "measures": {"rally_frames": 0}}}
    )
    assert nothing == [
        "Retraining: not suggested by the conditions, but ball tracking could not be judged - "
        "no rally was found in the tracked footage."
    ]


def test_progress_lines_before_anything_was_timed():
    line = track_match.format_progress(TrackingProgress("opening", message="Reading."))
    assert line == "[opening] Reading."
    assert track_match._clock(None) == "?"


def test_the_scoring_format_and_the_entered_score_reach_the_pipeline(video, fake):
    from tracking.rules import EnteredSet

    args = ["--score", "7-6(2), 6-2", "--no-ad", "--match-tiebreak", "--tiebreak-at", "none",
            "--games-per-set", "4", "--tiebreak-points", "5", "--match-tiebreak-points", "8",
            "--best-of", "5"]
    assert track_match.main([str(video), *BASE, *args]) == 0
    _, setup, _ = fake.calls[0]
    assert setup.score == (EnteredSet(7, 6, 2), EnteredSet(6, 2))


def test_the_scoring_format_is_built_from_the_options():
    args = ["--no-ad", "--match-tiebreak", "--tiebreak-at", "none", "--games-per-set", "4",
            "--tiebreak-points", "5", "--match-tiebreak-points", "8", "--best-of", "5"]
    parsed = track_match.build_parser().parse_args(["v.mp4", *BASE, *args])
    scoring = track_match.build_pipeline(parsed).config.scoring
    assert (scoring.ad_scoring, scoring.match_tiebreak, scoring.tiebreak_at) == (False, True, None)
    assert (scoring.games_per_set, scoring.tiebreak_points) == (4, 5)
    assert (scoring.match_tiebreak_points, scoring.best_of) == (8, 5)
    plain = track_match.build_parser().parse_args(["v.mp4", *BASE, "--tiebreak-at", "5"])
    standard = track_match.build_pipeline(plain).config.scoring
    assert standard.ad_scoring and standard.tiebreak_at == 5 and plain.score == ()


@pytest.mark.parametrize(
    "extra", [["--score", "six-four"], ["--tiebreak-at", "never"], ["--best-of", "2"]]
)
def test_a_scoring_answer_that_makes_no_sense_is_refused(video, extra, tmp_path):
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, *extra, "--pending-dir", str(tmp_path / "p")])
    assert caught.value.code == 2


class _Loaded:
    model = object()
    source = "ball-heatmap-v1@test"


def _learned(monkeypatch, *extra):
    """Builds the pipeline for `extra` with the model loader replaced; returns (pipeline, asks)."""
    from tracking import models

    asked = []
    monkeypatch.setattr(
        models,
        "load_ball_heatmap",
        lambda config, threads, size: asked.append((config.ball_model, threads, size)) or _Loaded(),
    )
    args = track_match.build_parser().parse_args(["v.mp4", *BASE, *extra])
    return track_match.build_pipeline(args), asked


def test_the_learned_ball_detector_is_opt_in_and_loads_the_pinned_model_once(monkeypatch):
    from tracking import ball

    assert track_match.build_pipeline(
        track_match.build_parser().parse_args(["v.mp4", *BASE])
    ).stages.ball_detector is None

    pipeline, asked = _learned(monkeypatch, "--ball-detector", "learned")
    first = pipeline.stages.ball_detector(None, 60.0)
    second = pipeline.stages.ball_detector(None, 60.0)
    assert asked == [("ball-heatmap-v1", None, (512, 288))]
    assert pipeline.config.models.ball_model == "ball-heatmap-v1"
    assert isinstance(first, ball.HeatmapBallDetector) and first is not second
    assert first.name == "ball-heatmap-v1@test [512x288 frame]" and first.span == 1


def test_the_hybrid_detector_runs_the_model_on_the_far_end_by_default(monkeypatch):
    from tracking import ball

    pipeline, _ = _learned(monkeypatch, "--ball-detector", "hybrid", "--ball-stride", "3")
    detector = pipeline.stages.ball_detector(None, 60.0)
    assert isinstance(detector, ball.HybridBallDetector)
    assert pipeline.config.heatmap.region == "far" and pipeline.config.heatmap.stride == 3
    assert detector.name == (
        "motion-ball-v1+ball-heatmap-v1@test [512x288 far(6m) stride 3 dense 0.5s]"
    )
    # The classic span at 60fps is 4; the learned one is 1 + a look-ahead of 2.
    assert detector.span == 4

    pipeline, _ = _learned(monkeypatch, "--ball-detector", "learned", "--ball-region", "far")
    assert pipeline.config.heatmap.region == "far"


@pytest.mark.parametrize("detector", ["learned", "hybrid"])
def test_restaging_does_not_load_the_learned_model(monkeypatch, detector):
    from tracking import models

    pipeline, asked = _learned(monkeypatch, "--ball-detector", detector, "--restage")
    assert asked == []  # nothing loaded while building the pipeline
    factory = pipeline.stages.ball_detector
    spec = models.model_spec("ball-heatmap-v1")
    learned = f"{spec.name}@{spec.release} [{pipeline.config.heatmap.tag()}]"
    expected = learned if detector == "learned" else f"motion-ball-v1+{learned}"
    assert factory.detector_name == expected
    factory(None, 60.0)
    factory(None, 60.0)
    assert len(asked) == 1  # loaded once, on first use


def test_an_eager_factory_names_its_detectors_as_they_are_named(monkeypatch):
    for detector in ("learned", "hybrid"):
        pipeline, asked = _learned(monkeypatch, "--ball-detector", detector)
        assert len(asked) == 1
        factory = pipeline.stages.ball_detector
        assert factory(None, 60.0).name == factory.detector_name


def test_the_backward_extension_is_switched_on_by_flag():
    plain = track_match.build_parser().parse_args(["v.mp4", *BASE])
    extended = track_match.build_parser().parse_args(["v.mp4", *BASE, "--extend-backward"])
    assert not track_match.build_pipeline(plain).config.ball.extend_backward
    assert track_match.build_pipeline(extended).config.ball.extend_backward


@pytest.mark.parametrize("stride", ["0", "two"])
def test_a_stride_that_is_not_a_positive_whole_number_is_refused(stride):
    with pytest.raises(SystemExit) as caught:
        track_match.build_parser().parse_args(["v.mp4", *BASE, "--ball-stride", stride])
    assert caught.value.code == 2


class _LoadedV2:
    model = object()
    source = "ball-heatmap-v2@test"


def _learned_v2(monkeypatch, *extra):
    """Builds the pipeline for `extra` with the v2 loader replaced; returns (pipeline, asks)."""
    from tracking import models

    asked = []
    monkeypatch.setattr(
        models,
        "load_ball_peaks",
        lambda config, threads: asked.append((config.ball_model, threads)) or _LoadedV2(),
    )
    monkeypatch.setattr(models, "load_ball_heatmap", lambda *a: pytest.fail("v1 loader used"))
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--ball-model", "ball-heatmap-v2", *extra]
    )
    return track_match.build_pipeline(args), asked


def test_ball_heatmap_v2_is_opt_in_and_builds_the_two_stage_detector(monkeypatch):
    from tracking import ball

    pipeline, asked = _learned_v2(monkeypatch, "--ball-detector", "learned")
    detector = pipeline.stages.ball_detector(None, 60.0)
    pipeline.stages.ball_detector(None, 60.0)
    assert asked == [("ball-heatmap-v2", None)]
    assert pipeline.config.models.ball_model == "ball-heatmap-v2"
    assert pipeline.config.heatmap.contract == "v2"
    assert isinstance(detector, ball.HeatmapV2Detector) and detector.span == 2
    assert detector.name == "ball-heatmap-v2@test [v2 512x288+fine(6m x0.75) bg 15x1s]"
    assert detector.name == pipeline.stages.ball_detector.detector_name


def test_the_v2_hybrid_runs_the_far_court_stage_alone_by_default(monkeypatch):
    from tracking import ball

    pipeline, _ = _learned_v2(monkeypatch, "--ball-detector", "hybrid")
    detector = pipeline.stages.ball_detector(None, 60.0)
    assert isinstance(detector, ball.HybridBallDetector)
    assert detector.name == "motion-ball-v1+ball-heatmap-v2@test [v2 fine(6m x0.75) bg 15x1s]"


def test_changing_the_ball_model_changes_what_the_checkpoints_are_fingerprinted_by(monkeypatch):
    v1, _ = _learned(monkeypatch, "--ball-detector", "learned")
    v2, _ = _learned_v2(monkeypatch, "--ball-detector", "learned")
    # Both feed TrackerPipeline._fingerprint: the models entry and the detector's name.
    assert repr(v1.config.models) != repr(v2.config.models)
    assert v1.stages.ball_detector.detector_name != v2.stages.ball_detector.detector_name


def test_restaging_with_v2_loads_nothing_until_a_detector_is_built(monkeypatch):
    from tracking import models

    pipeline, asked = _learned_v2(monkeypatch, "--ball-detector", "learned", "--restage")
    spec = models.model_spec("ball-heatmap-v2")
    assert asked == [] and pipeline.stages.ball_detector.detector_name == (
        f"{spec.name}@{spec.release} [v2 512x288+fine(6m x0.75) bg 15x1s]"
    )


def test_a_stride_with_v2_is_a_problem_the_user_can_fix(video, capsys, tmp_path):
    with pytest.raises(SystemExit) as caught:
        track_match.main(
            [str(video), *BASE, "--ball-detector", "learned", "--ball-model", "ball-heatmap-v2",
             "--ball-stride", "3", "--pending-dir", str(tmp_path)]
        )
    assert caught.value.code == 2
    assert "--ball-stride must be 1 with ball-heatmap-v2" in capsys.readouterr().err


def test_the_v2_compat_file_runs_through_the_v1_path(monkeypatch):
    from tracking import ball

    asked = []
    from tracking import models

    monkeypatch.setattr(
        models,
        "load_ball_heatmap",
        lambda config, threads, size: asked.append(config.ball_model) or _Loaded(),
    )
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--ball-detector", "learned", "--ball-model", "ball-heatmap-v2-compat"]
    )
    pipeline = track_match.build_pipeline(args)
    assert asked == ["ball-heatmap-v2-compat"] and pipeline.config.heatmap.contract == "v1"
    assert isinstance(pipeline.stages.ball_detector(None, 60.0), ball.HeatmapBallDetector)
