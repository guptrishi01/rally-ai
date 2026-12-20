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
    CheckpointMismatchError,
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


def test_lines_printed_before_an_error_exit_reach_the_log_before_it(
    video, tmp_path, monkeypatch
):
    """A job's stdout and stderr go to one log. stdout is block-buffered there,
    so a fallback line printed before a weights error landed after it."""
    import io
    import sys

    order: list[str] = []

    class Buffered(io.StringIO):
        def flush(self):
            if self.getvalue():
                order.append(self.getvalue())
                self.seek(0)
                self.truncate()

    class Direct(io.StringIO):
        def write(self, text):
            order.append(text)
            return len(text)

    def build(_args):
        print("The hybrid stroke classifier was not used.")
        # A failure with no "will not help" line, so the error is the whole write.
        raise track_match.TrackingError("Re-aim the camera.")

    monkeypatch.setattr(sys, "stdout", Buffered())
    monkeypatch.setattr(sys, "stderr", Direct())
    monkeypatch.setattr(track_match, "build_pipeline", build)
    with pytest.raises(SystemExit):
        track_match.main([str(video), *BASE, "--date", "2026-01-01"])
    assert [line.strip() for line in order] == [
        "The hybrid stroke classifier was not used.",
        "error: Re-aim the camera.",
    ]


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
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--ball-model", "ball-heatmap-v1", *extra]
    )
    return track_match.build_pipeline(args), asked


def test_the_v1_model_loads_the_pinned_model_once(monkeypatch):
    from tracking import ball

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


def test_ball_heatmap_v2_builds_the_two_stage_detector(monkeypatch):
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


# The default ball detector (6.4.0): v2 with classic, falling back to classic.


def test_by_default_the_ball_is_found_by_v2_with_classic(monkeypatch):
    from tracking import ball, models

    asked = []
    monkeypatch.setattr(
        models, "load_ball_peaks",
        lambda config, threads: asked.append(config.ball_model) or _LoadedV2(),
    )
    pipeline = track_match.build_pipeline(track_match.build_parser().parse_args(["v.mp4", *BASE]))
    detector = pipeline.stages.ball_detector(None, 60.0)
    assert asked == ["ball-heatmap-v2"] and isinstance(detector, ball.HybridBallDetector)
    assert pipeline.config.heatmap.region == "far" and pipeline.config.heatmap.contract == "v2"
    assert detector.name == "motion-ball-v1+ball-heatmap-v2@test [v2 fine(6m x0.75) bg 15x1s]"


def test_a_detector_named_without_a_model_uses_v2(monkeypatch):
    pipeline, asked = _learned_v2(monkeypatch, "--ball-detector", "learned")
    args = track_match.build_parser().parse_args(["v.mp4", *BASE, "--ball-detector", "learned"])
    assert args.ball_model is None
    assert track_match.build_pipeline(args).config.models.ball_model == "ball-heatmap-v2"


def test_the_default_falls_back_to_classic_with_a_line_when_v2_cannot_load(
    monkeypatch, capsys
):
    from tracking import models

    monkeypatch.delenv(models.ORT_PROVIDERS_ENV, raising=False)
    # conftest points the weights folder at an empty one.
    pipeline = track_match.build_pipeline(track_match.build_parser().parse_args(["v.mp4", *BASE]))
    assert pipeline.stages.ball_detector is None
    assert repr(pipeline.config.models) == repr(track_match.TrackerConfig().models)
    assert repr(pipeline.config.heatmap) == repr(track_match.HeatmapConfig())
    out = capsys.readouterr().out
    assert "default detector (ball-heatmap-v2 with classic) could not be loaded" in out
    assert "classic detector is used" in out


@pytest.mark.parametrize(
    "providers", ["CUDAExecutionProvider", "CPUExecutionProvider, CUDAExecutionProvider"]
)
def test_a_gpu_that_fails_to_start_is_an_error_not_a_switch_to_classic(
    monkeypatch, capsys, providers
):
    from tracking import models

    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, providers)

    def fail(config, threads):
        raise models.ModelError("onnxruntime opened c.onnx on CPUExecutionProvider instead.")

    monkeypatch.setattr(models, "load_ball_peaks", fail)
    args = track_match.build_parser().parse_args(["v.mp4", *BASE])
    with pytest.raises(models.ModelError) as raised:
        track_match.build_pipeline(args)
    message = str(raised.value)
    assert models.ORT_PROVIDERS_ENV in message and "not swapped for classic" in message
    assert "opened c.onnx on CPUExecutionProvider" in message
    assert "classic detector is used" not in capsys.readouterr().out


def test_a_gpu_that_fails_to_start_exits_2_with_the_message(video, monkeypatch, capsys):
    from tracking import models

    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CUDAExecutionProvider")

    def fail(config, threads):
        raise models.ModelError("CUDA could not start.")

    monkeypatch.setattr(models, "load_ball_peaks", fail)
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01"])
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert "error: " in captured.err and "CUDA could not start." in captured.err
    assert "Traceback" not in captured.err
    assert "classic detector is used" not in captured.out


@pytest.mark.parametrize("value", [None, "", "CPUExecutionProvider", " CPUExecutionProvider , "])
def test_only_a_non_cpu_provider_counts_as_asking_for_a_gpu(monkeypatch, value):
    from tracking import models

    if value is None:
        monkeypatch.delenv(models.ORT_PROVIDERS_ENV, raising=False)
    else:
        monkeypatch.setenv(models.ORT_PROVIDERS_ENV, value)
    assert track_match.gpu_requested() is False


def test_a_named_detector_that_cannot_load_is_an_error():
    from tracking import models

    args = track_match.build_parser().parse_args(["v.mp4", *BASE, "--ball-detector", "hybrid"])
    with pytest.raises(models.ModelError):
        track_match.build_pipeline(args)



@pytest.mark.parametrize(
    "extra",
    [["--ball-model", "ball-heatmap-v1"], ["--ball-model", "ball-heatmap-v2"],
     ["--ball-region", "frame"], ["--ball-stride", "1"]],
)
def test_naming_a_model_option_without_a_detector_makes_a_load_failure_an_error(extra, capsys):
    # conftest points the weights folder at an empty one: a request that cannot be met
    # is refused, never quietly swapped for classic.
    from tracking import models

    args = track_match.build_parser().parse_args(["v.mp4", *BASE, *extra])
    with pytest.raises(models.ModelError):
        track_match.build_pipeline(args)
    assert "classic detector is used" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [["--ball-model", "ball-heatmap-v2"], ["--ball-region", "far"], ["--ball-stride", "2"]],
)
def test_learned_options_with_the_classic_detector_are_refused(extra):
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--ball-detector", "classic", *extra]
    )
    with pytest.raises(ValueError, match="nothing with --ball-detector classic"):
        track_match.build_pipeline(args)


def test_the_stride_defaults_to_one_when_not_given():
    args = track_match.build_parser().parse_args(["v.mp4", *BASE])
    assert args.ball_stride is None and track_match.HeatmapConfig.stride == 1
    assert not track_match.ball_options_named(args)

def test_a_default_restage_records_the_checkpoints_detector_without_a_note(monkeypatch):
    from tracking import models

    monkeypatch.setattr(models, "load_ball_peaks", lambda *a: pytest.fail("loaded"))
    args = track_match.build_parser().parse_args(["v.mp4", *BASE, "--restage"])
    pipeline = track_match.build_pipeline(args)
    assert pipeline.stages.ball_detector is None
    assert pipeline.stages.ball_detector_named is False
    named = track_match.build_pipeline(
        track_match.build_parser().parse_args(
            ["v.mp4", *BASE, "--restage", "--ball-detector", "classic"]
        )
    )
    assert named.stages.ball_detector_named is True


class _MismatchOnce(FakePipeline):
    """Refuses the first run as checkpoints from other settings, like a pre-6.4.0 work folder."""

    def ingest(self, video, setup, **kwargs):
        from tracking.pipeline import CheckpointMismatchError

        if not self.calls:
            self.calls.append(None)
            raise CheckpointMismatchError("Checkpoints were made with a different fingerprint.")
        return super().ingest(video, setup, **kwargs)


def test_resuming_old_checkpoints_by_default_carries_on_with_classic(
    video, tmp_path, monkeypatch, capsys
):
    from tracking import models

    monkeypatch.delenv(models.ORT_PROVIDERS_ENV, raising=False)
    pipeline = _MismatchOnce(tmp_path / "pending")
    built = []
    monkeypatch.setattr(
        track_match, "build_pipeline", lambda args: built.append(args.ball_detector) or pipeline
    )
    assert track_match.main([str(video), *BASE, "--date", "2026-01-01"]) == 0
    assert built == [None, "classic"]
    out = capsys.readouterr().out
    assert "carries on with the classic detector" in out and "Staged:" in out


@pytest.mark.parametrize(
    "providers", ["CUDAExecutionProvider", "CUDAExecutionProvider,CPUExecutionProvider"]
)
def test_old_checkpoints_with_a_gpu_requested_stop_instead_of_switching_to_classic(
    video, tmp_path, monkeypatch, capsys, providers
):
    from tracking import models

    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, providers)
    pipeline = _MismatchOnce(tmp_path / "pending")
    built = []
    monkeypatch.setattr(
        track_match, "build_pipeline", lambda args: built.append(args.ball_detector) or pipeline
    )
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01"])
    assert caught.value.code == 2 and built == [None]
    captured = capsys.readouterr()
    assert "carries on with the classic detector" not in captured.out
    assert "Staged:" not in captured.out
    assert models.ORT_PROVIDERS_ENV in captured.err and "--force" in captured.err
    assert "different fingerprint" in captured.err


def test_old_checkpoints_with_only_the_cpu_requested_still_carry_on_with_classic(
    video, tmp_path, monkeypatch, capsys
):
    from tracking import models

    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CPUExecutionProvider")
    pipeline = _MismatchOnce(tmp_path / "pending")
    built = []
    monkeypatch.setattr(
        track_match, "build_pipeline", lambda args: built.append(args.ball_detector) or pipeline
    )
    assert track_match.main([str(video), *BASE, "--date", "2026-01-01"]) == 0
    assert built == [None, "classic"]
    assert "carries on with the classic detector" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        ["--ball-detector", "hybrid"],
        ["--ball-model", "ball-heatmap-v1"],
        ["--force"],
        ["--restage"],
    ],
)
def test_a_mismatch_is_not_retried_when_the_detector_was_named_or_forced(
    video, tmp_path, monkeypatch, capsys, extra
):
    pipeline = _MismatchOnce(tmp_path / "pending")
    built = []
    monkeypatch.setattr(
        track_match, "build_pipeline", lambda args: built.append(args.ball_detector) or pipeline
    )
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01", *extra])
    assert caught.value.code == 2 and len(built) == 1
    assert "different fingerprint" in capsys.readouterr().err


def test_cpu_threads_limit_the_ball_model_and_torch(monkeypatch):
    from tracking import models

    limited = []
    monkeypatch.setattr(models, "limit_torch_threads", limited.append)
    pipeline, asked = _learned_v2(monkeypatch, "--cpu-threads", "2")
    assert asked == [("ball-heatmap-v2", 2)]
    assert limited == [2]
    assert pipeline.config.heatmap.threads == 2


def test_cpu_threads_are_a_speed_setting_not_a_ball_option(monkeypatch):
    from tracking import models

    monkeypatch.setattr(models, "limit_torch_threads", lambda threads: None)
    args = track_match.build_parser().parse_args(["v.mp4", *BASE, "--cpu-threads", "2"])
    assert not track_match.ball_options_named(args)
    plain, _ = _learned_v2(monkeypatch)
    capped, _ = _learned_v2(monkeypatch, "--cpu-threads", "2")
    assert plain.stages.ball_detector.detector_name == capped.stages.ball_detector.detector_name
    assert repr(plain.config.models) == repr(capped.config.models)


def test_cpu_threads_survive_the_fallback_to_classic(monkeypatch, capsys):
    from tracking import models

    def missing(config, threads):
        raise models.WeightsMissingError("no weights here")

    monkeypatch.delenv(models.ORT_PROVIDERS_ENV, raising=False)
    monkeypatch.setattr(models, "load_ball_peaks", missing)
    monkeypatch.setattr(models, "limit_torch_threads", lambda threads: None)
    args = track_match.build_parser().parse_args(["v.mp4", *BASE, "--cpu-threads", "3"])
    pipeline = track_match.build_pipeline(args)
    assert "classic detector is used" in capsys.readouterr().out
    assert pipeline.config.heatmap.threads == 3


def test_cpu_threads_without_torch_say_so_and_carry_on(monkeypatch, capsys):
    from tracking import models

    def no_torch(threads):
        raise models.BackendMissingError("torch is not installed")

    monkeypatch.setattr(models, "limit_torch_threads", no_torch)
    _learned_v2(monkeypatch, "--cpu-threads", "2")
    assert "torch is not installed" in capsys.readouterr().out


def test_a_restage_with_cpu_threads_loads_nothing(monkeypatch):
    from tracking import models

    monkeypatch.setattr(models, "limit_torch_threads", lambda threads: pytest.fail("torch"))
    args = track_match.build_parser().parse_args(
        ["v.mp4", *BASE, "--restage", "--cpu-threads", "2"]
    )
    track_match.build_pipeline(args)


@pytest.mark.parametrize("threads", ["0", "-1", "two", "1.5"])
def test_a_thread_count_that_is_not_a_positive_whole_number_is_refused(threads):
    with pytest.raises(SystemExit):
        track_match.build_parser().parse_args(["v.mp4", *BASE, "--cpu-threads", threads])


# --- failures another run cannot fix say so ----------------------------------


def _fails_with(error, video, monkeypatch, capsys, *extra):
    def build(_args):
        raise error

    monkeypatch.setattr(track_match, "build_pipeline", build)
    with pytest.raises(SystemExit) as caught:
        track_match.main([str(video), *BASE, "--date", "2026-01-01", *extra])
    assert caught.value.code == 2
    return capsys.readouterr()


def _no_resume_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(track_match.NO_RESUME_MARKER)]


def test_a_court_that_was_not_found_says_another_run_will_not_help(video, monkeypatch, capsys):
    """The web app's Resume runs the same command on the same frames; the log
    has to say when that cannot change anything, and what to do instead."""
    captured = _fails_with(
        CalibrationFailedError("Court calibration abstained at 1.0s: no lines."),
        video, monkeypatch, capsys,
    )
    (line,) = _no_resume_lines(captured.err)
    assert "court" in line and "--keypoints" in line
    assert "error: Court calibration abstained" in captured.err


@pytest.mark.parametrize("kind", ["WeightsMissingError", "WeightsChecksumError", "ModelError"])
def test_a_model_that_cannot_be_provided_says_another_run_will_not_help(
    video, monkeypatch, capsys, kind
):
    from tracking import models

    captured = _fails_with(getattr(models, kind)("expects its file at X."), video, monkeypatch,
                           capsys)
    (line,) = _no_resume_lines(captured.err)
    assert "model" in line


def test_checkpoints_from_other_settings_say_another_run_will_not_help(
    video, monkeypatch, capsys
):
    captured = _fails_with(
        CheckpointMismatchError("different fingerprint"), video, monkeypatch, capsys, "--force"
    )
    (line,) = _no_resume_lines(captured.err)
    assert "settings" in line


def test_a_variable_frame_rate_refusal_says_another_run_will_not_help(
    video, monkeypatch, capsys
):
    from tracking import video as video_stage

    captured = _fails_with(
        video_stage.VariableFrameRateError("variable frame rate."), video, monkeypatch, capsys
    )
    assert len(_no_resume_lines(captured.err)) == 1


def test_a_video_that_is_gone_says_another_run_will_not_help(tmp_path, capsys):
    with pytest.raises(SystemExit):
        track_match.main([str(tmp_path / "nope.mp4"), *BASE])
    captured = capsys.readouterr()
    (line,) = _no_resume_lines(captured.err)
    assert "video" in line


@pytest.mark.parametrize("make", [
    lambda: OSError(28, "No space left on device"),
    lambda: track_match.TrackingError("Chunk checkpoint(s) [3] could not be read back."),
    lambda: __import__("tracking.video", fromlist=["x"]).VideoUnreadableError("ffmpeg stopped"),
    lambda: ValueError("something else"),
])
def test_a_failure_another_run_may_get_past_is_not_ruled_out(video, monkeypatch, capsys, make):
    """A full disk, a checkpoint that could not be read back, a decode that
    died: running again can help, so nothing claims otherwise."""
    captured = _fails_with(make(), video, monkeypatch, capsys)
    assert _no_resume_lines(captured.err) == []
