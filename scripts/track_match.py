"""CLI: a fixed-camera match video -> staged pending-review JSON, no SwingVision.

Usage:
    python scripts/track_match.py match.mp4 --host "Tamsin" --guest "Alex" \\
        --host-starts near --result W [--date 2026-08-21] [--opponent Alex]

    # Part of the recording only, into a scratch folder:
    python scripts/track_match.py match.mp4 --host Tamsin --guest Alex \\
        --host-starts far --result L --start 355 --end 600 \\
        --pending-dir C:/scratch/pending

    # Automatic calibration abstained? Mark the court by hand:
    python scripts/track_match.py match.mp4 ... --keypoints court.json

    # Say how the match was scored, and the final score if you know it:
    python scripts/track_match.py match.mp4 ... --score "7-6(2), 6-2" \
        [--no-ad] [--match-tiebreak] [--games-per-set 6] [--tiebreak-at 6]

The rules of the game are used to read what was tracked (which hits are
points, where one was missed) and to settle a point winner nobody saw
only when every legal reading agrees. --score narrows the legal readings;
it never overwrites something seen, and a contradiction is reported.

Tracking is slow - roughly 80ms a 1080p frame on a laptop CPU, hours for a
whole match - so it runs in chunks, each saved as it finishes. If the run
is interrupted (Ctrl+C, a crash, the machine sleeping), run the same
command again: finished chunks are not redone (--resume, the default).
--force discards the checkpoints and any staged file for this video and
starts over. A video that is already staged is skipped unless --force.

Each tracked chunk also leaves, next to its checkpoint, its ball candidates
(chunk_NNNN_candidates.npz - re-run linking and events on them with
scripts/replay_events.py <work folder>) and its per-stage timing
(chunk_NNNN_timing.json); the run's totals go to timing_summary.json and
one "Timing:" line is printed at the end.

Only stages the match (ingest). Review, the footage check and finalize
are the existing steps, unchanged:
    python scripts/resolve_reviews.py <pending.json> ...
    python scripts/verify_footage.py <pending.json> match.mp4
then SwingVisionImportPipeline.finalize(<pending.json>).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from datetime import date as dates
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.review import load_pending, unresolved_flags  # noqa: E402
from tracking import models, rules  # noqa: E402
from tracking import timing as timing_stage  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.assemble import MatchSetup, TrackingBlock  # noqa: E402
from tracking.awake import awake_while  # noqa: E402
from tracking.ball import (  # noqa: E402
    HeatmapBallDetector,
    HeatmapV2Detector,
    HybridBallDetector,
    MotionBallDetector,
)
from tracking.config import (  # noqa: E402
    DeadTimeConfig,
    HeatmapConfig,
    PipelineConfig,
    ScoringConfig,
    TrackerConfig,
)
from tracking.pipeline import (  # noqa: E402
    CalibrationFailedError,
    CheckpointMismatchError,
    ManualKeypoints,
    TrackerPipeline,
    TrackerStages,
    TrackingError,
    TrackingProgress,
)

# Trained ball models `--ball-model` may name.
BALL_MODELS = ("ball-heatmap-v1", "ball-heatmap-v2", "ball-heatmap-v2-compat")
# The ball detector used when --ball-detector is not given (6.4.0): v2 with the classic
# detector, chosen on 399 human-labelled held-out frames (docs/ball-model-training.md,
# section 11). Falls back to classic, with a printed line, when it cannot be loaded.
DEFAULT_BALL_DETECTOR = "hybrid"
DEFAULT_BALL_MODEL = "ball-heatmap-v2"
# The options that set up the learned detector (and so mean nothing with classic).
LEARNED_BALL_OPTIONS = ("ball_model", "ball_region", "ball_stride")

def _seconds(value: str) -> float:
    """argparse type for a non-negative number of seconds.

    Args:
        value: The raw argument.

    Returns:
        The seconds.

    Raises:
        argparse.ArgumentTypeError: If it is not a number of at least 0.
    """
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {value!r}") from error
    if seconds < 0:
        raise argparse.ArgumentTypeError("seconds cannot be negative")
    return seconds


def _stride(value: str) -> int:
    """argparse type for a frame stride: a whole number of at least 1.

    Args:
        value: The raw argument.

    Returns:
        The stride.

    Raises:
        argparse.ArgumentTypeError: If it is not a whole number of at least 1.
    """
    try:
        stride = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number.") from error
    if stride < 1:
        raise argparse.ArgumentTypeError("a stride must be at least 1.")
    return stride


def _threads(value: str) -> int:
    """argparse type for a CPU thread count: a whole number of at least 1.

    Args:
        value: The raw argument.

    Returns:
        The thread count.

    Raises:
        argparse.ArgumentTypeError: If it is not a whole number of at least 1.
    """
    try:
        threads = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number.") from error
    if threads < 1:
        raise argparse.ArgumentTypeError("a thread count must be at least 1.")
    return threads


def _rating(value: str) -> int:
    """argparse type for a 1-5 self-assessment rating.

    Args:
        value: The raw argument.

    Returns:
        The rating.

    Raises:
        argparse.ArgumentTypeError: If it is not a whole number from 1 to 5,
            which data/schema.sql's CHECK would otherwise reject only at
            finalize, after every point had been reviewed.
    """
    try:
        rating = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from error
    if not 1 <= rating <= 5:
        raise argparse.ArgumentTypeError("ratings run from 1 to 5")
    return rating


def _first_server(value: str) -> tuple[int, str]:
    """argparse type for one set's first server, written SET=me|opponent.

    Args:
        value: The raw argument, e.g. "1=me".

    Returns:
        (set number, "me" or "opponent").

    Raises:
        argparse.ArgumentTypeError: If it is not in that form.
    """
    number, _, who = value.partition("=")
    if not number.strip().isdigit() or who.strip() not in ("me", "opponent"):
        raise argparse.ArgumentTypeError(f"expected SET=me or SET=opponent, got {value!r}")
    return int(number), who.strip()


def _score(value: str) -> tuple[rules.EnteredSet, ...]:
    """argparse type for the final score, e.g. "7-6(2), 6-2" (your games first).

    Args:
        value: The raw argument.

    Returns:
        The sets.

    Raises:
        argparse.ArgumentTypeError: If it cannot be read.
    """
    try:
        return rules.parse_score(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _tiebreak_at(value: str) -> int | None:
    """argparse type for the games-all a tiebreak is played at, or "none".

    Args:
        value: The raw argument.

    Returns:
        The number of games, or None for an advantage set.

    Raises:
        argparse.ArgumentTypeError: If it is neither a whole number nor "none".
    """
    if value.strip().lower() == "none":
        return None
    if not value.strip().isdigit():
        raise argparse.ArgumentTypeError(f"expected a number of games or 'none', got {value!r}")
    return int(value)


def scoring_from(args: argparse.Namespace) -> ScoringConfig:
    """The scoring format the arguments describe.

    Args:
        args: Parsed arguments.

    Returns:
        The format.

    Raises:
        ValueError: If the format is one nobody plays.
    """
    return ScoringConfig(
        ad_scoring=not args.no_ad,
        games_per_set=args.games_per_set,
        tiebreak_at=args.tiebreak_at,
        tiebreak_points=args.tiebreak_points,
        match_tiebreak=args.match_tiebreak,
        match_tiebreak_points=args.match_tiebreak_points,
        best_of=args.best_of,
    )


def build_parser() -> argparse.ArgumentParser:
    """Defines the command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, help="The fixed-camera recording.")
    parser.add_argument("--host", required=True, help="Your name - the tracked player.")
    parser.add_argument("--guest", required=True, help="Your opponent's name.")
    parser.add_argument(
        "--host-starts",
        required=True,
        choices=["near", "far"],
        help="Which end you were at (near = the camera's end) when tracking begins.",
    )
    parser.add_argument("--host-hand", choices=["right", "left"], default="right")
    parser.add_argument("--guest-hand", choices=["right", "left"], default="right")
    parser.add_argument("--result", required=True, choices=["W", "L"], help="Match result.")
    parser.add_argument(
        "--date", help="ISO match date; the video file's modification date if omitted."
    )
    parser.add_argument("--opponent", help="Opponent's name for the record; --guest if omitted.")
    parser.add_argument("--start", type=_seconds, help="First second of video to track.")
    parser.add_argument("--end", type=_seconds, help="Last second of video to track.")
    again = parser.add_mutually_exclusive_group()
    again.add_argument(
        "--resume",
        action="store_true",
        help="Carry on from finished chunks (the default; here for clarity).",
    )
    again.add_argument(
        "--force",
        action="store_true",
        help="Discard checkpoints and any staged file for this video, and start over.",
    )
    again.add_argument(
        "--restage",
        action="store_true",
        help="Stage the match again from the existing checkpoints without tracking anything "
        "(seconds, not hours): for after a change to segmentation, scoring or notes. Works "
        "on checkpoints tracked under earlier settings; replaces the staged file.",
    )
    parser.add_argument(
        "--keypoints",
        type=Path,
        help="JSON file of court keypoints marked by hand (name -> [x, y] pixels), used "
        "instead of automatic calibration.",
    )
    parser.add_argument("--tracked-identity", help="Your name, cross-checked against --host.")
    parser.add_argument(
        "--player-appearance",
        help='What you were wearing, e.g. "grey shirt" - helps the footage check.',
    )
    parser.add_argument(
        "--first-server",
        type=_first_server,
        action="append",
        default=[],
        metavar="SET=WHO",
        help="Who served first in a set (me or opponent), e.g. 1=me; repeat per set. "
        "Cross-checked against the tracked serve order.",
    )
    scoring = parser.add_argument_group(
        "scoring", "How the match was scored. The defaults are the standard game."
    )
    scoring.add_argument(
        "--score",
        type=_score,
        default=(),
        help='The final score, your games first, e.g. "7-6(2), 6-2" (a match tiebreak as its '
        'points, "10-7"). Narrows which unseen point winners are possible; never overwrites '
        "what was seen.",
    )
    scoring.add_argument(
        "--no-ad", action="store_true", help="No-ad scoring: the point at deuce decides the game."
    )
    scoring.add_argument("--games-per-set", type=int, default=ScoringConfig.games_per_set)
    scoring.add_argument(
        "--tiebreak-at",
        type=_tiebreak_at,
        default=ScoringConfig.tiebreak_at,
        help="Games-all at which a tiebreak is played (6), or 'none' for advantage sets.",
    )
    scoring.add_argument("--tiebreak-points", type=int, default=ScoringConfig.tiebreak_points)
    scoring.add_argument(
        "--match-tiebreak",
        action="store_true",
        help="The deciding set is a match tiebreak.",
    )
    scoring.add_argument(
        "--match-tiebreak-points", type=int, default=ScoringConfig.match_tiebreak_points
    )
    scoring.add_argument("--best-of", type=int, default=ScoringConfig.best_of)
    parser.add_argument("--energy-rating", type=_rating, help="Your energy, 1-5.")
    parser.add_argument("--mental-rating", type=_rating, help="Your mental state, 1-5.")
    parser.add_argument("--location", help="Where the match was played.")
    parser.add_argument(
        "--reviewer-note", help="Anything odd about this recording, shown during review."
    )
    parser.add_argument("--pending-dir", type=Path, help="Where to stage the match.")
    parser.add_argument("--work-dir", type=Path, help="Where to keep chunk checkpoints.")
    parser.add_argument(
        "--chunk-seconds", type=_seconds, default=PipelineConfig.chunk_seconds,
        help="Seconds of video per checkpointed chunk.",
    )
    parser.add_argument(
        "--overlap-seconds", type=_seconds, default=PipelineConfig.overlap_seconds,
        help="Extra seconds read on each side of a chunk.",
    )
    parser.add_argument(
        "--no-pose", action="store_true", help="Name strokes from the ball alone (faster)."
    )
    parser.add_argument(
        "--stroke-classifier",
        choices=["rules", "learned", "hybrid"],
        help="Who names strokes (default: hybrid - the rules keep Serve and Overhead, the "
        "learned model names forehand/backhand - falling back to the rules when no pinned "
        "model file is installed).",
    )
    parser.add_argument(
        "--skip-dead-time",
        action="store_true",
        help="Listen first and skip stretches with no ball-strike sounds (faster; off by "
        "default - a very quiet point could be skipped, and every skip is listed).",
    )
    parser.add_argument(
        "--ball-detector", choices=["classic", "learned", "hybrid"], default=None,
        help="'learned' uses a trained ball model (--ball-model; its pinned weights must "
        "be in the per-user models folder) instead of the classic detector; 'hybrid' uses both, "
        "the learned one only where --ball-region says. Default: hybrid with ball-heatmap-v2, "
        "which found the ball in 89%% of 309 human-labelled held-out frames against classic's "
        "65%% (docs/ball-model-training.md, section 11); it falls back to classic, with a "
        "printed line, when its weights or onnxruntime are missing, and carries on with "
        "classic when resuming checkpoints tracked with it. Naming any --ball-* option makes "
        "either an error instead. Checkpoints made with another detector or other settings are "
        "refused.",
    )
    parser.add_argument(
        "--ball-model",
        choices=BALL_MODELS,
        default=None,
        help="Which trained ball model 'learned'/'hybrid' use (default ball-heatmap-v2; "
        "pinned weights in the per-user models folder). ball-heatmap-v2 runs two ONNX "
        "stages - the whole picture and a "
        "far-court crop - three frames per pass, and needs `pip install onnxruntime`; with it "
        "--ball-region far runs the far-court stage alone and --ball-stride must be 1. "
        "ball-heatmap-v2-compat is v2's whole-picture network behind v1's contract "
        "(docs/ball-model-training.md, section 10).",
    )
    parser.add_argument(
        "--ball-region", choices=["frame", "far"],
        help="Where the learned model runs: the whole picture, or only where a ball over the "
        "far half can be (several times faster). Default: frame for learned, far for hybrid.",
    )
    parser.add_argument(
        "--ball-stride", type=_stride, default=None,
        help="Run the learned model on every Nth frame until it finds something, then on "
        "every frame for a moment (faster; frames since the last probe are not lost). "
        "Default: 1.",
    )
    parser.add_argument(
        "--cpu-threads", type=_threads, default=None,
        help="The most CPU threads each model library may use: the learned ball model "
        "(onnxruntime or torch) and the player and pose models (torch). Default: each "
        "library's own choice, usually every core, which can make them compete. A speed "
        "setting only - it is not a ball-detector option, and checkpoints tracked with "
        "another value still resume.",
    )
    parser.add_argument(
        "--extend-backward", action="store_true",
        help="Offline: grow each ball path backward in time from its later motion. Off by "
        "default: on the held-out stretch it lost a far shot (docs/ball-model-training.md, 9).",
    )
    return parser


def ball_options_named(args: argparse.Namespace) -> bool:
    """Whether any ball-detector option was given on the command line.

    Only a run that names none of them gets the default's quiet fallback to
    classic; naming a detector, model, region or stride is a request, so a
    model that cannot be loaded is then an error rather than a silent switch.

    Args:
        args: Parsed arguments.

    Returns:
        True when --ball-detector, --ball-model, --ball-region or
        --ball-stride was given.
    """
    return any(
        getattr(args, name, None) is not None
        for name in ("ball_detector", *LEARNED_BALL_OPTIONS)
    )


def gpu_requested() -> bool:
    """Whether `RALLYAI_ORT_PROVIDERS` asks for anything other than the CPU.

    A run that names a GPU provider is a run meant to use the learned ball
    model on that GPU (a cluster re-track), so failing to load it must stop
    the run rather than quietly fall back to classic for hours.

    Returns:
        True when the variable names at least one non-CPU provider.
    """
    raw = os.environ.get(models.ORT_PROVIDERS_ENV, "")
    names = [name.strip() for name in raw.split(",") if name.strip()]
    return any(name != "CPUExecutionProvider" for name in names)


def learned_ball_factory(config: TrackerConfig, hybrid: bool = False, lazy: bool = False):
    """A per-chunk factory for the learned (or hybrid) ball detector, loading the model once.

    Args:
        config: The tracker's configuration (`models.ball_model` names the
            entry; `heatmap` says how it is run).
        hybrid: Pair it with the classic detector (`HybridBallDetector`).
        lazy: Load the model only when the first detector is built, not
            now. Used by `--restage`, which builds none: the ball was found
            when the checkpoints were tracked.

    Returns:
        (calibration, frame rate) -> a fresh detector. It carries a
        `detector_name` attribute - the name its detectors will have -
        that is known without loading anything.

    Raises:
        models.ModelError: When not lazy and the weights are missing or
            are not the pinned file.
    """
    settings = config.heatmap
    two_stage = settings.contract == "v2"

    def load():
        """Loads the configured model (v1 heatmap or v2 two-stage)."""
        if two_stage:
            return models.load_ball_peaks(config.models, settings.threads)
        return models.load_ball_heatmap(config.models, settings.threads, settings.input_size)

    loaded = []
    if not lazy:
        loaded.append(load())
        source = loaded[0].source
    else:
        spec = models.model_spec(config.models.ball_model)
        source = f"{spec.name}@{spec.release}"

    def make(calibration, fps):
        """Builds one chunk's detector."""
        if not loaded:
            loaded.append(load())
        model = loaded[0]
        if two_stage:
            learned = HeatmapV2Detector(
                model.model, config.ball, model.source, settings, calibration, fps
            )
        else:
            learned = HeatmapBallDetector(
                model.model, config.ball, model.source, 1, settings, calibration, fps
            )
        if not hybrid:
            return learned
        classic = MotionBallDetector(calibration, config.ball, fps)
        return HybridBallDetector(classic, learned, config.ball, settings.merge_px)

    learned_name = f"{source} [{settings.tag()}]"
    make.detector_name = f"{MotionBallDetector.name}+{learned_name}" if hybrid else learned_name
    return make


def build_pipeline(args: argparse.Namespace) -> TrackerPipeline:
    """Builds the pipeline the arguments ask for.

    Args:
        args: Parsed arguments.

    Returns:
        The pipeline.

    Raises:
        models.ModelError: When a named learned detector cannot load, or the
            default one cannot while `RALLYAI_ORT_PROVIDERS` asks for a GPU.
        ValueError: When the ball options contradict each other.
    """
    pipeline = PipelineConfig(
        chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        work_dir=args.work_dir,
    )
    imports = ImportConfig(pending_dir=args.pending_dir) if args.pending_dir else ImportConfig()
    stages = TrackerStages(use_pose=not args.no_pose)
    config = TrackerConfig(
        pipeline=pipeline,
        dead_time=DeadTimeConfig(enabled=args.skip_dead_time),
        scoring=scoring_from(args),
    )
    stages.stroke_classifier = stroke_classifier_from(args, config)
    if args.extend_backward:
        config = replace(config, ball=replace(config.ball, extend_backward=True))
    threads = getattr(args, "cpu_threads", None)
    if threads is not None:
        config = replace(config, heatmap=replace(config.heatmap, threads=threads))
        if not args.restage:
            limit_torch(threads)
    detector = getattr(args, "ball_detector", None)
    defaulted = not ball_options_named(args)
    if detector == "classic" and any(
        getattr(args, name, None) is not None for name in LEARNED_BALL_OPTIONS
    ):
        raise ValueError(
            "--ball-model, --ball-region and --ball-stride set up the learned detector; "
            "they do nothing with --ball-detector classic."
        )
    if defaulted and args.restage:
        # A re-stage finds no ball: the staged match records the checkpoints' detector,
        # and only a detector someone named is worth a note when it differs.
        stages.ball_detector_named = False
        return TrackerPipeline(config, imports, stages)
    if detector != "classic":
        hybrid = (detector or DEFAULT_BALL_DETECTOR) == "hybrid"
        region = args.ball_region or ("far" if hybrid else "frame")
        name = getattr(args, "ball_model", None) or DEFAULT_BALL_MODEL
        stride = args.ball_stride if args.ball_stride is not None else HeatmapConfig.stride
        contract = "v2" if models.model_spec(name).task == "ball_peaks" else "v1"
        if contract == "v2" and stride != 1:
            raise ValueError(
                "--ball-stride must be 1 with ball-heatmap-v2: one pass already answers three "
                "frames."
            )
        config = replace(
            config,
            models=replace(config.models, ball_model=name),
            heatmap=replace(
                config.heatmap, region=region, stride=stride, contract=contract
            ),
        )
        try:
            stages.ball_detector = learned_ball_factory(config, hybrid, lazy=args.restage)
        except models.ModelError as error:
            if not defaulted:
                raise
            if gpu_requested():
                # A GPU was asked for: a silent switch to classic would run for hours on
                # the wrong detector, which is exactly what the GPU check exists to stop.
                raise models.ModelError(
                    f"{models.ORT_PROVIDERS_ENV} asks for a GPU, so the default ball detector "
                    f"({name} with classic) must load; it is not swapped for classic. {error}"
                ) from error
            print(
                f"Ball: the default detector ({name} with classic) could not be "
                f"loaded, so the classic detector is used. {error}"
            )
            config = replace(
                config, models=TrackerConfig().models, heatmap=HeatmapConfig(threads=threads)
            )
    return TrackerPipeline(config, imports, stages)


def limit_torch(threads: int) -> None:
    """Applies `--cpu-threads` to torch, saying so when torch is not installed.

    Without torch the players are found by motion and no pose is read, so
    there is nothing to limit there and the run carries on.

    Args:
        threads: The thread count asked for.
    """
    try:
        models.limit_torch_threads(threads)
    except models.BackendMissingError:
        print("--cpu-threads: torch is not installed, so only the ball model is limited.")


def stroke_classifier_from(args: argparse.Namespace, config: TrackerConfig):
    """The stroke classifier `--stroke-classifier` asks for (None means the rules).

    Args:
        args: Parsed arguments.
        config: Supplies the stroke settings and the model registry entry.

    Returns:
        The classifier, or None for the rules. Without the flag, a missing
        model falls back to the rules with a printed line; with it, the
        error is raised.
    """
    from tracking import stroke_model

    asked = getattr(args, "stroke_classifier", None)
    choice = replace(config.stroke_model, classifier=asked or "hybrid")
    classifier, why = stroke_model.classifier_for_run(
        choice, config.strokes, config.models, explicit=asked is not None
    )
    if why:
        print(why)
    return classifier


def setup_and_retraining_lines(tracking: dict) -> list[str]:
    """The camera-setup and retraining lines printed after staging.

    Both are informational: neither blocks review or finalize.

    Args:
        tracking: The staged match's `tracking` block.

    Returns:
        Lines for a person.
    """
    lines = []
    setup = tracking.get("camera_setup")
    if setup:
        lines.append(f"Camera setup: {setup['headline']}")
        lines.extend(f"  {line}" for line in setup.get("consequences") or [])
        if setup.get("reshoot"):
            lines.append(
                "  Re-shooting from higher up, further back and centred would help most."
            )
    retraining = tracking.get("retraining") or {}
    if retraining.get("recommended"):
        lines.append(f"Retraining suggested (informational): {retraining['note']}")
    elif (retraining.get("measures") or {}).get("rally_frames") == 0:
        # "Not weak" would claim a measurement that was never made.
        lines.append(
            "Retraining: not suggested by the conditions, but ball tracking could not be "
            "judged - no rally was found in the tracked footage."
        )
    elif retraining.get("compared", True):
        lines.append(
            "Retraining: not suggested - the footage is within the conditions the ball "
            "detector was tuned on, and ball tracking was not weak."
        )
    else:
        lines.append(
            "Retraining: could not be judged - no conditions reference is installed "
            "(scripts/measure_conditions.py makes one)."
        )
    return lines


def _clock(seconds: float | None) -> str:
    """Formats a duration as h:mm:ss, or "?" when unknown."""
    if seconds is None:
        return "?"
    whole = int(round(seconds))
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def format_progress(progress: TrackingProgress) -> str:
    """One line describing a progress report.

    Args:
        progress: The report.

    Returns:
        The line.
    """
    line = f"[{progress.stage}]"
    if progress.chunks_total and progress.video_seconds:
        line += (
            f" {progress.chunks_done}/{progress.chunks_total} chunks"
            f" ({progress.video_seconds_done / 60:.1f} of {progress.video_seconds / 60:.1f}"
            " min of video)"
        )
    if progress.seconds_per_video_minute is not None:
        line += (
            f", {progress.seconds_per_video_minute:.0f}s per video minute,"
            f" ETA {_clock(progress.eta_seconds)}"
        )
    return f"{line} {progress.message}".rstrip()


def _match_date(args: argparse.Namespace) -> str:
    """The match date: as given, or the video file's modification date."""
    if args.date:
        return args.date
    stamp = args.video.stat().st_mtime
    found = dates.fromtimestamp(stamp).isoformat()
    print(f"No --date given: using {found}, the video file's modification date.")
    return found


# Written before the error when running the same command again cannot change the
# outcome. The web app's job list reads it from the job's log (restated as
# `webapp.tracking_jobs.NO_RESUME_MARKER`; a test holds the two together) and
# withholds Resume, which runs exactly the same command.
NO_RESUME_MARKER = "Tracking again will not help: "


def no_resume_advice(error: Exception) -> str | None:
    """Why running the same command again cannot get past an error, if it cannot.

    Only failures that are certain to repeat are named: the same frames give
    the same calibration, the same folder holds the same model file and the
    same checkpoints. A full disk, a decode that died or a checkpoint that
    could not be read back may well go through next time, so they get None.

    Args:
        error: What stopped the run.

    Returns:
        A sentence saying why and what to do instead, or None when another
        run may help.
    """
    if isinstance(error, CalibrationFailedError):
        return (
            "the court was not found in this video, and another run reads the same frames. "
            "Use the camera check on the Overview to see what the camera position needs and "
            "record again, or track from the command line with --keypoints (the court's "
            "keypoints marked by hand)."
        )
    if isinstance(error, CheckpointMismatchError):
        return (
            "the progress saved for this video was made with other settings, and another run "
            "finds the same checkpoints. The message below says how to track again from the "
            "start."
        )
    if isinstance(error, models.ModelError):
        return (
            "a model this run was asked to use could not be loaded, and another run looks for "
            "the same file. Install it as the message below says or choose another ball "
            "detector, then start the video again (in the dashboard: dismiss this job first)."
        )
    if isinstance(error, video_stage.VariableFrameRateError):
        return (
            "this video's frame rate varies and this configuration refuses such files; "
            "another run reads the same file. Convert it to a constant frame rate or record "
            "again."
        )
    return None


def _error_exit_text(error: Exception) -> str:
    """The text an error exit writes: the no-resume line, when one applies, then the error."""
    advice = no_resume_advice(error)
    return (f"{NO_RESUME_MARKER}{advice}\n" if advice else "") + f"error: {error}\n"


@awake_while
def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, tracks and stages the match, and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 when staged (or already staged), 2 on a problem
        the user can fix.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    if not args.video.is_file():
        parser.exit(
            2,
            f"{NO_RESUME_MARKER}the video file is not where this run was told to find it. "
            "Send the video again.\n"
            f"error: no such video: {args.video}\n",
        )
    try:
        setup = MatchSetup.from_start_end(
            args.host,
            args.guest,
            args.host_starts,
            host_hand=args.host_hand,
            guest_hand=args.guest_hand,
            score=args.score,
        )
        keypoints = ManualKeypoints.from_file(args.keypoints) if args.keypoints else None
        overrides = {
            field: getattr(args, field)
            for field in (
                "player_appearance",
                "energy_rating",
                "mental_rating",
                "location",
                "reviewer_note",
            )
            if getattr(args, field) not in (None, "")
        }

        used = []

        def ingest():
            """Tracks (or re-stages) and stages the match with the current arguments."""
            pipeline = build_pipeline(args)
            used.append(pipeline)
            return pipeline.ingest(
                args.video,
                setup,
                date=_match_date(args),
                opponent=args.opponent or args.guest,
                result=args.result,
                first_server_by_set=dict(args.first_server) or None,
                tracked_identity=args.tracked_identity,
                start=args.start,
                end=args.end,
                keypoints=keypoints,
                force=args.force,
                restage=args.restage,
                progress=lambda progress: print(format_progress(progress), flush=True),
                **overrides,
            )

        try:
            json_path = ingest()
        except CheckpointMismatchError as error:
            # Checkpoints from before 6.4.0 were tracked with classic, the old default; a
            # resumed run carries on with it rather than being refused.
            if ball_options_named(args) or args.force or args.restage:
                raise
            if gpu_requested():
                # A GPU was asked for: carrying on with classic would run for hours on the
                # wrong detector (or mismatch again), so stop and say how to re-track.
                raise CheckpointMismatchError(
                    f"{models.ORT_PROVIDERS_ENV} asks for a GPU, so the run does not carry "
                    "on with the classic detector over checkpoints made with other settings. "
                    "Use --force to track again from the start, or move the work folder "
                    f"aside. {error}"
                ) from error
            print(
                "Ball: these checkpoints were tracked with another ball detector, so the run "
                "carries on with the classic detector. Use --force to track again with the "
                "default (ball-heatmap-v2 with classic)."
            )
            args.ball_detector = "classic"
            json_path = ingest()
    except (
        TrackingError,
        ValueError,
        OSError,
        video_stage.VideoError,
        models.ModelError,
    ) as error:
        # ModelError covers missing or mismatched weights (WeightsMissingError,
        # WeightsChecksumError): something the user fixes, not a crash. Lines
        # already printed (a fallback, say) go out first, so a log reads in order.
        sys.stdout.flush()
        parser.exit(2, _error_exit_text(error))
    timing = getattr(used[-1], "last_timing", None) if used else None
    if timing:
        # Per-stage totals; chunk_NNNN_timing.json and timing_summary.json in the work
        # folder hold the detail.
        print(timing_stage.summary_line(timing))
    print(f"Staged: {json_path}")
    record = load_pending(json_path)
    if record.tracking:
        block = TrackingBlock.from_dict(record.tracking)
        if block.notes:
            print(f"Coverage: {block.notes[0]}")
        for line in setup_and_retraining_lines(record.tracking):
            print(line)
    flags = unresolved_flags(record)
    print(f"{len(flags)} point(s) need review before this match can be finalized.")
    for note in record.import_notes:
        print(f"NOTE: {note}")
    print(
        "Next: review the points (scripts/resolve_reviews.py or the browser), optionally "
        f"check them against the footage (scripts/verify_footage.py {json_path} "
        f"{args.video}), then finalize."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
