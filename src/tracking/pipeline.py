"""The tracker as a front door: one video in, one staged match out.

`TrackerPipeline.ingest` mirrors `SwingVisionImportPipeline.ingest`: it
stages a pending-review JSON file and never touches SQL. Everything after
staging - the review modal and `scripts/resolve_reviews.py`, the footage
check, `finalize` - runs unchanged, because the match is built exactly as
the SwingVision path builds one: the tracker's `RawShotRow`s go through
the same, unmodified `reconstruct.reconstruct_all`, every point arrives
`needs_review=True`, and the informational notes go into `import_notes`.

What is different about a tracked match
---------------------------------------
* `MatchRecord.source_file` is the video. The shot rows the tracker
  emitted live in `MatchRecord.tracking["shots"]`, and
  `swingvision_import.sources.parse_sources` hands them back wherever a
  later step would have re-read the export - so `verify_footage` works on
  a tracked match. Pass `clock_offset=assemble.video_clock_offset`: tracker
  times are the video's own timestamps, with nothing to measure.
* Each point carries its serve attempt's `tracking` block (a provenance
  trace per shot), and the match the run's: video, range, calibration,
  model versions, coverage, quality, and whether a retrained ball model is
  recommended (`retraining_advice`).

How a long recording is walked
------------------------------
At about 80ms a 1080p frame a 95-minute match is 7.5 hours of CPU, on a
machine short of memory. So the run is split into chunks (`stitch`); each
is read with overlap, tracked, and written to a checkpoint file as soon
as it is done. A run that is killed carries on from the first chunk with
no checkpoint - the repo's incremental-state rule: an existing output
means skip. Memory is bounded by one chunk's working set plus the
match's compact results, whatever the match's length. Progress (chunks
done, ETA) is reported through a callback, which is what a web request
would poll (see `TrackingProgress`).

Re-running `ingest` on a video that is already staged does nothing and
returns the staged file, unless `force` is given - which also discards
the checkpoints. Checkpoints written under different settings are
refused rather than mixed in (`CheckpointMismatchError`).

`restage=True` is the third way: stage the match again from the
checkpoints that exist, tracking nothing. Everything after the chunks -
stitching, the change-of-ends review, strokes, segmentation, scoring,
notes - is done afresh with the current code and settings, so a change
there costs seconds, not hours. Checkpoints tracked under earlier
settings are accepted for this (their chunk-level results are used as
they are) and a note says so.

Nothing about the court is guessed: when calibration abstains, the run
stops with `CalibrationFailedError`, which says why and how to supply the
court's keypoints by hand (`ManualKeypoints`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from pathlib import Path

import numpy as np

from swingvision_import import reconstruct, review
from swingvision_import.config import ImportConfig
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.records import MatchRecord, SetRecord

from . import assemble as assemble_stage
from . import ball as ball_stage
from . import calibrate, court, models
from . import conditions as conditions_stage
from . import deadtime as deadtime_stage
from . import drift as drift_stage
from . import ends as ends_stage
from . import events as events_stage
from . import landing as landing_stage
from . import players as players_stage
from . import replay as replay_stage
from . import rules as rules_stage
from . import segment as segment_stage
from . import strokes as strokes_stage
from . import timing as timing_stage
from . import video as video_stage
from .assemble import MatchSetup, TrackedMatch, TrackingBlock
from .ball import BallDetector, CandidateStream, SceneSampler, SceneStats, link_candidates
from .calibrate import Calibration, CalibrationResult
from .conditions import ConditionsReference
from .config import PipelineConfig, RetrainingConfig, TrackerConfig
from .deadtime import DeadTimePlan
from .events import AudioOnsets, EventQuality, EventTrack
from .players import PersonDetector, PlayerTracker, PlayerTracks
from .segment import EXCLUDED
from .stitch import (
    ChunkResult,
    ChunkWindow,
    CompactBallTrack,
    StitchedMatch,
    decode_holes,
    merge_chunks,
    plan_chunks,
    pose_key,
    relabel_players,
)
from .strokes import PoseEstimator, PoseSample, StrokeClassifier
from .video import PtsIndex, VideoFrame, VideoSource

logger = logging.getLogger(__name__)

SOURCE = "tracker-pipeline-v1"
PRODUCER = "independent-tracker"
CHECKPOINT_FORMAT = 1
_SEGMENT_STRIDE = 1_000_000


class TrackingError(Exception):
    """A tracking run could not go on; the message says what to do."""


class CalibrationFailedError(TrackingError):
    """The court could not be calibrated, so nothing on it can be placed."""


class CheckpointMismatchError(TrackingError):
    """Checkpoints exist from a run with different settings."""


@dataclass(frozen=True)
class _Named:
    """Stands in for a model when staging again: only its name is needed."""

    name: str


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ManualKeypoints:
    """Court keypoints a person marked, for when automatic calibration abstains.

    Attributes:
        points: Keypoint name (`tracking.court.keypoint_names`, e.g.
            "near_baseline:left_singles") to its (x, y) pixel position.
        image_size: (width, height) of the frame they were marked on, or
            None for "the video's own size".
        template_kind: "doubles" or "singles".
    """

    points: Mapping[str, tuple[float, float]]
    image_size: tuple[int, int] | None = None
    template_kind: str = "doubles"

    @classmethod
    def from_dict(cls, data: Mapping) -> ManualKeypoints:
        """Reads keypoints from a JSON-shaped mapping.

        Two shapes are accepted: `{"points": {...}, "image_size": [w, h],
        "template": "doubles"}`, or the points mapping on its own.

        Args:
            data: The mapping.

        Returns:
            The keypoints.

        Raises:
            ValueError: If a point is not an (x, y) pair or the size is
                not (width, height).
        """
        if isinstance(data.get("points"), Mapping):
            raw, size = data["points"], data.get("image_size")
            template = data.get("template", "doubles")
        else:
            raw, size, template = data, None, "doubles"
        points = {}
        for name, value in raw.items():
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"Keypoint {name!r} must be an [x, y] pair, got {value!r}.")
            points[str(name)] = (float(value[0]), float(value[1]))
        if size is not None and (not isinstance(size, (list, tuple)) or len(size) != 2):
            raise ValueError(f"image_size must be [width, height], got {size!r}.")
        return cls(points, None if size is None else (int(size[0]), int(size[1])), template)

    @classmethod
    def from_file(cls, path: Path | str) -> ManualKeypoints:
        """Reads keypoints from a JSON file.

        Args:
            path: The file.

        Returns:
            The keypoints.

        Raises:
            ValueError: If the file is not valid JSON of either shape.
            OSError: If it cannot be read.
        """
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{Path(path).name}: not valid JSON ({error}).") from error
        if not isinstance(data, dict):
            raise ValueError(f"{Path(path).name}: expected a JSON object of keypoints.")
        return cls.from_dict(data)

    def identity(self) -> str:
        """A stable description, so checkpoints know which calibration made them."""
        payload = {
            "points": {k: list(v) for k, v in sorted(self.points.items())},
            "image_size": self.image_size,
            "template": self.template_kind,
        }
        return "manual:" + hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


@dataclass
class TrackerStages:
    """Every model and reader the pipeline uses, each injectable.

    Anything left None is built from the configuration when a run starts:
    the pinned YOLO person and pose models (falling back, with a note, to
    the classic motion detector and to no pose when they cannot be
    loaded), the classic motion ball detector, the rule stroke classifier,
    and the real video, audio and calibration readers. Tests pass fakes;
    no test needs torch or a model file.

    Attributes:
        person_detector: Finds people in a frame.
        pose_estimator: Finds a hitter's keypoints; None to load the
            pinned model (when `use_pose`).
        use_pose: False to judge strokes from the ball alone, without
            loading a pose model.
        ball_detector: (calibration, frame rate) -> a fresh detector for
            one chunk. Detectors keep state, so each chunk gets its own.
        ball_detector_named: False when `ball_detector` is only a default
            nobody asked for by name: a re-stage then records the
            checkpoints' detector without a note that another was asked for.
        stroke_classifier: Names each hit's stroke.
        event_detector: (ball, players, calibration, audio, config) ->
            `EventTrack`; `events.detect_events` by default.
        audio_reader: (video, start, end) -> onsets, or None when the
            audio cannot be read.
        frame_reader: (video, start, end, index) -> frames in order.
        video_loader: video -> `VideoSource` (header, PTS index, checksum).
        calibrator: (video, at) -> a `CalibrationResult`.
        audio_curve_reader: video -> the whole recording's raw onset curve
            (`deadtime.read_onset_curve`), or None without audio; used
            only by the dead-time pre-pass.
        alignment_judge: (video, current, candidate, start, end) ->
            (current's, candidate's) `calibrate.line_alignment_px` on the
            stretch's frames; decides whether a re-calibration is adopted.
        staging_reader: (video, start, end) -> RGB frames in order, for the
            looks taken at staging (crispness bursts, `tracking.drift`
            probes); the real decoder by default. Kept apart from
            `frame_reader` so those looks never count as tracking reads.
    """

    person_detector: PersonDetector | None = None
    pose_estimator: PoseEstimator | None = None
    use_pose: bool = True
    ball_detector: Callable[[Calibration, float | None], BallDetector] | None = None
    ball_detector_named: bool = True
    stroke_classifier: StrokeClassifier | None = None
    event_detector: Callable[..., EventTrack] | None = None
    audio_reader: Callable[[Path, float, float], AudioOnsets | None] | None = None
    frame_reader: Callable[[Path, float, float, PtsIndex | None], Iterable[VideoFrame]] | None = (
        None
    )
    video_loader: Callable[[Path], VideoSource] | None = None
    calibrator: Callable[[Path, float], CalibrationResult] | None = None
    audio_curve_reader: Callable[[Path], np.ndarray | None] | None = None
    alignment_judge: (
        Callable[[Path, Calibration, Calibration, float, float], tuple[float | None, float | None]]
        | None
    ) = None
    staging_reader: Callable[[Path, float, float], Iterable[np.ndarray]] | None = None


@dataclass
class TrackingProgress:
    """How far a run has got - what a CLI prints and a web job reports.

    A dataclass, so `webapp.jobs.JobRegistry.update` can store it as-is.

    Attributes:
        stage: "skipped", "opening", "calibrating", "tracking",
            "assembling" or "staged".
        chunks_total: Chunks in the run.
        chunks_done: Chunks finished, resumed ones included.
        chunks_resumed: Chunks taken from checkpoints rather than tracked.
        video_seconds: Length of the run's stretch of video.
        video_seconds_done: How much of it is finished.
        elapsed_seconds: Wall-clock seconds spent tracking in this run.
        eta_seconds: Estimated seconds still to go, once a chunk has been
            tracked in this run; None before.
        seconds_per_video_minute: Wall-clock seconds per minute of video,
            measured on the chunks tracked in this run.
        message: A sentence for a person.
    """

    stage: str
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_resumed: int = 0
    video_seconds: float = 0.0
    video_seconds_done: float = 0.0
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    seconds_per_video_minute: float | None = None
    message: str = ""


# --------------------------------------------------------------------------
# Retraining recommended?
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrainingAdvice:
    """Whether a ball model retrained on footage like this would help.

    Informational only: it never blocks staging, review or finalize.

    Attributes:
        recommended: Whether to say so.
        weak_tracking: Whether ball or event tracking was weak.
        conditions: How the footage differs from the reference the ball
            detector was tuned on, one plain phrase each; empty when it
            does not markedly (or could not be compared).
        measures: The numbers the decision was made on.
        note: The sentence for `import_notes`, or None.
        provisional: Whether any threshold used was a fallback rather
            than one derived from the measured reference.
        compared: Whether conditions were compared with a reference at
            all.
    """

    recommended: bool
    weak_tracking: bool
    conditions: tuple[str, ...]
    measures: dict
    note: str | None
    provisional: bool = False
    compared: bool = True

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        out = asdict(self)
        out["conditions"] = list(self.conditions)
        return out


def _weak_limits(
    reference: ConditionsReference | None, config: RetrainingConfig
) -> tuple[float, float, bool, dict | None]:
    """Coverage and confidence floors: relative to the reference when measured."""
    baseline = None if reference is None else reference.tracking
    if baseline and baseline.get("rally_coverage") and baseline.get("rally_mean_confidence"):
        return (
            config.relative_coverage * float(baseline["rally_coverage"]),
            config.relative_confidence * float(baseline["rally_mean_confidence"]),
            False,
            baseline,
        )
    return config.weak_coverage, config.weak_confidence, True, None


def retraining_advice(
    ball: CompactBallTrack,
    stretches: Iterable[tuple[float, float]],
    events: EventQuality,
    scene: SceneStats | None,
    config: RetrainingConfig | None = None,
    reference: ConditionsReference | None = None,
    image_size: tuple[int, int] | None = None,
    fps: float | None = None,
    crispness: float | None = None,
) -> RetrainingAdvice:
    """Decides whether to recommend retraining the ball model on this footage.

    Never blocking: the result is an informational note. The footage's
    look is compared with the measured reference (`conditions.compare`),
    and ball coverage with the reference's own measured coverage when it
    has one.

    Args:
        ball: The run's ball state.
        stretches: (start, end) of every point's rally - where coverage
            is judged, since most of a match is not play.
        events: The run's event quality, for how many results are unknown.
        scene: The run's court brightness and colour.
        config: Margins and fallbacks.
        reference: The conditions the detector was tuned on; None when
            there is no reference (conditions are then not compared, and
            the note says so).
        image_size: The run's frame (width, height), compared with the
            reference's resolution.
        fps: The run's nominal frame rate, compared with the reference's.
        crispness: The run's median frame-to-frame crispness
            (`conditions.crispness`), compared with the reference's.

    Returns:
        The advice, with the numbers it rests on.
    """
    config = config or RetrainingConfig()
    stretches = list(stretches)
    frames, seen, confidence = ball.coverage_over(stretches)
    coverage = seen / frames if frames else 0.0
    weak_points = sum(ball.quality(start, end).weak for start, end in stretches)
    floor, confidence_floor, fallback, baseline = _weak_limits(reference, config)
    reasons = []
    if frames and (coverage < floor or confidence < confidence_floor):
        against = (
            f" against {float(baseline['rally_coverage']):.0%} and "
            f"{float(baseline['rally_mean_confidence']):.2f} on the reference recording"
            if baseline
            else ""
        )
        reasons.append(
            f"a ball position in {coverage:.0%} of rally frames, mean confidence "
            f"{confidence:.2f}{against}"
        )
    if stretches and weak_points / len(stretches) > config.weak_point_share:
        reasons.append(f"weak on {weak_points} of {len(stretches)} points")
    if events.shots and events.abstention_rate > config.max_abstention:
        reasons.append(f"no result for {events.abstention_rate:.0%} of shots")
    check = conditions_stage.compare(scene, reference, config, image_size, fps, crispness)
    measures = dict(check.measures)
    measures.update(
        {
            "rally_frames": frames,
            "rally_coverage": round(coverage, 3),
            "rally_mean_confidence": round(confidence, 3),
            "weak_points": weak_points,
            "points": len(stretches),
            "result_abstention": round(events.abstention_rate, 3),
            "coverage_floor": round(floor, 3),
            "confidence_floor": round(confidence_floor, 3),
            "weak_reasons": reasons,
        }
    )
    weak = bool(reasons)
    found = list(check.conditions)
    tail = " This is informational: nothing is blocked, and every point is reviewed as usual."
    if fallback and weak:
        tail = (
            " The coverage thresholds are provisional fallbacks: the reference has no measured "
            "tracking baseline." + tail
        )
    if not check.compared and scene is not None:
        tail = (
            " The footage's lighting and court colour could not be compared: no conditions "
            "reference is installed." + tail
        )
    if found:
        lead = f"Retraining the ball model is suggested: {'; '.join(found)}."
        if weak:
            lead += f" Ball tracking was also weak here ({'; '.join(reasons)})."
        elif not frames:
            # Nothing was found to measure, which is not the same as holding up:
            # on the robustness bench a clay-coloured copy of the reference
            # footage gave no hit at all and was reported as having held up.
            lead += (
                " Whether ball tracking held up could not be checked: no rally was found in "
                "the tracked footage, which on match footage usually means the ball was not "
                "seen at all."
            )
        else:
            lead += (
                " Ball tracking held up on this match, but the detector has not been tried in "
                "these conditions before."
            )
        note = lead + tail
    elif weak:
        note = (
            f"Ball tracking was weak on this match ({'; '.join(reasons)}), although the lighting "
            "and court colour are within the range the ball detector was tuned on. A ball model "
            "trained on more footage like this would help." + tail
        )
    else:
        note = None
    return RetrainingAdvice(
        recommended=note is not None,
        weak_tracking=weak,
        conditions=tuple(found),
        measures=measures,
        note=note,
        provisional=fallback,
        compared=check.compared,
    )


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def _atomic_write(path: Path, data: bytes) -> None:
    """Writes a file so a kill mid-write never leaves half of it behind."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


class CheckpointStore:
    """One run's work folder: a manifest, the calibration, a file per chunk.

    Chunk files are pickles of `stitch.ChunkResult`, written atomically.
    They are this program's own files in a folder it made; do not load
    checkpoints from anywhere else (unpickling runs code).

    Attributes:
        folder: The folder.
    """

    def __init__(self, folder: Path) -> None:
        """Initializes the store; nothing is created until written.

        Args:
            folder: The run's work folder.
        """
        self.folder = Path(folder)

    @property
    def manifest_path(self) -> Path:
        """Where the manifest is."""
        return self.folder / "manifest.json"

    @property
    def calibration_path(self) -> Path:
        """Where the calibration is."""
        return self.folder / "calibration.json"

    def chunk_path(self, index: int) -> Path:
        """Where one chunk's checkpoint is.

        Args:
            index: The chunk's index.

        Returns:
            Its file's path.
        """
        return self.folder / f"chunk_{index:04d}.pkl"

    def candidates_path(self, index: int) -> Path:
        """Where one chunk's ball-candidate sidecar is (`tracking.replay`).

        Args:
            index: The chunk's index.

        Returns:
            Its file's path.
        """
        return replay_stage.candidates_path(self.folder, index)

    def timing_path(self, index: int) -> Path:
        """Where one chunk's timing record is (`tracking.timing`).

        Args:
            index: The chunk's index.

        Returns:
            Its file's path.
        """
        return self.folder / f"chunk_{index:04d}_timing.json"

    @property
    def timing_summary_path(self) -> Path:
        """Where the run's timing totals are."""
        return self.folder / "timing_summary.json"

    def read_manifest(self) -> dict | None:
        """Reads the manifest.

        Returns:
            It, or None when there is none (or it is unreadable).
        """
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def write_manifest(self, manifest: dict) -> None:
        """Writes the manifest, creating the folder.

        Args:
            manifest: JSON-ready description of the run.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))

    def save_calibration(self, calibration: Calibration) -> None:
        """Keeps the run's calibration.

        Args:
            calibration: The calibration.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        data = json.dumps(calibration.to_dict(), indent=2).encode("utf-8")
        _atomic_write(self.calibration_path, data)

    def load_calibration(self) -> Calibration | None:
        """Reads the kept calibration.

        Returns:
            It, or None when there is none (or it is unreadable).
        """
        try:
            data = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            return Calibration.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def has_chunk(self, index: int) -> bool:
        """Whether a chunk's checkpoint exists.

        Args:
            index: The chunk's index.

        Returns:
            True when its file is there.
        """
        return self.chunk_path(index).is_file()

    def save_chunk(self, result: ChunkResult) -> Path:
        """Writes one chunk's checkpoint.

        Args:
            result: The chunk's output.

        Returns:
            The file written.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.chunk_path(result.window.index)
        payload = {"format": CHECKPOINT_FORMAT, "result": result}
        _atomic_write(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        return path

    def load_chunk(self, index: int) -> ChunkResult | None:
        """Reads one chunk's checkpoint.

        Args:
            index: The chunk's index.

        Returns:
            The chunk's output, or None when the file is missing, from
            another format, or unreadable - it is then tracked again.
        """
        path = self.chunk_path(index)
        try:
            payload = pickle.loads(path.read_bytes())  # noqa: S301 - our own checkpoint
        except FileNotFoundError:
            return None
        except Exception as error:  # noqa: BLE001 - any unreadable file is re-tracked
            logger.warning("Checkpoint %s is unreadable (%s); tracking it again.", path.name, error)
            return None
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            logger.warning("Checkpoint %s is from another format; tracking it again.", path.name)
            return None
        result = payload.get("result")
        return result if isinstance(result, ChunkResult) else None

    def clear(self) -> None:
        """Deletes the whole folder."""
        shutil.rmtree(self.folder, ignore_errors=True)


# --------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------


@dataclass
class _Run:
    """Everything one `ingest` call works with (internal).

    Attributes:
        video: The recording, resolved.
        source: Its header, PTS index and checksum.
        start: The run's first moment.
        end: Its last moment.
        windows: The chunks.
        store: The checkpoint folder.
        calibration: The court calibration.
        calibration_source: How it was made ("auto@..." or "manual:...").
        person: The person detector.
        pose: The pose estimator, or None.
        ball_factory: Makes a fresh ball detector per chunk.
        ball_name: That detector's name.
        notes: Run notes gathered on the way, for `import_notes`.
        resumed: Indexes of chunks taken from checkpoints.
        dead_time: The dead-time pre-pass's plan, or None when it did not
            run (or heard nothing to plan from).
        landings: Landing estimates cached for this run.
        fingerprint: The run's settings fingerprint (the manifest's),
            recorded in each candidate sidecar.
        timings: Chunk index to its `timing.StageClock` and counts, while
            the chunk is between tracking and its checkpoint being saved.
    """

    video: Path
    source: VideoSource
    start: float
    end: float
    windows: tuple[ChunkWindow, ...]
    store: CheckpointStore
    calibration: Calibration
    calibration_source: str
    person: PersonDetector
    pose: PoseEstimator | None
    ball_factory: Callable[[Calibration, float | None], BallDetector]
    ball_name: str
    notes: list[str] = field(default_factory=list)
    resumed: set[int] = field(default_factory=set)
    dead_time: DeadTimePlan | None = None
    landings: dict = field(default_factory=dict)
    fingerprint: str = ""
    timings: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkCalibration:
    """The calibration a chunk is tracked with, and how it was chosen (internal).

    Attributes:
        calibration: The calibration to use.
        drift_px: How far the court had moved from the run's own
            calibration at the chunk's start, or None when not measured.
        checked: Whether a re-calibration was attempted.
        recalibrated: Whether a re-calibration was adopted.
        alignment_px: (in use, re-calibration) line alignment, when judged.
        jump_px: How far a refused re-calibration put the court from the
            calibration in use, when it was refused for moving it further
            than `PipelineConfig.max_recalibrate_jump`; None otherwise.
    """

    calibration: Calibration
    drift_px: float | None
    checked: bool
    recalibrated: bool = False
    alignment_px: tuple[float | None, float | None] | None = None
    jump_px: float | None = None


def _slug(text: str) -> str:
    """A filename-safe version of a video's name."""
    return review.slugify_filename(text)[:40]


class TrackerPipeline:
    """Turns a fixed-camera match video into a staged, reviewable match.

    The tracker's counterpart of `SwingVisionImportPipeline`: `ingest`
    stages a pending JSON file and never touches SQL; review, the footage
    check and `finalize` are the existing pipeline's, unchanged.
    """

    def __init__(
        self,
        config: TrackerConfig | None = None,
        import_config: ImportConfig | None = None,
        stages: TrackerStages | None = None,
    ) -> None:
        """Initializes the pipeline.

        Args:
            config: Tracker settings, chunking included.
            import_config: Where staged matches go (`pending_dir`) and the
                database `finalize` writes to - the same object the
                SwingVision pipeline takes.
            stages: Injected models and readers; built from `config` when
                omitted.
        """
        self.config = config or TrackerConfig()
        self.import_config = import_config or ImportConfig()
        self.stages = stages or TrackerStages()
        # The last run's timing totals (`timing.summarize`), or None.
        self.last_timing: dict | None = None

    # ------------------------------------------------------------------
    # Readers, defaulting to the real ones
    # ------------------------------------------------------------------

    def _load_video(self, video: Path) -> VideoSource:
        """Opens the recording: header, PTS index, checksum."""
        if self.stages.video_loader is not None:
            return self.stages.video_loader(video)
        return video_stage.load_video(video, self.config.video)

    def _frames(
        self, video: Path, start: float, end: float, index: PtsIndex | None
    ) -> Iterable[VideoFrame]:
        """Decodes a stretch of the recording."""
        if self.stages.frame_reader is not None:
            return self.stages.frame_reader(video, start, end, index)
        return video_stage.iter_frames(
            video, start=start, end=end, index=index, config=self.config.video
        )

    def _audio(self, video: Path, start: float, end: float) -> AudioOnsets | None:
        """Reads a stretch's sharp sounds."""
        if self.stages.audio_reader is not None:
            return self.stages.audio_reader(video, start, end)
        return events_stage.read_audio_onsets(video, start, end, self.config.events)

    def _match_audio(self, run: _Run) -> AudioOnsets | None:
        """The whole run's sharp sounds, read chunk by chunk.

        Each chunk's stretch is read with its overlap, exactly as it was
        when the chunk was tracked (onset strengths are scaled within
        the stretch read), and only the onsets inside the stretch it
        owns are kept.

        Returns:
            The onsets in time order, or None when no chunk's audio could
            be read.
        """
        times, strengths = [], []
        for window in run.windows:
            heard = self._audio(run.video, window.read_start, window.read_end)
            if heard is None:
                continue
            keep = np.array([window.owns(float(t)) for t in heard.times], dtype=bool)
            times.append(np.asarray(heard.times)[keep])
            strengths.append(np.asarray(heard.strengths)[keep])
        if not times:
            return None
        return AudioOnsets(np.concatenate(times), np.concatenate(strengths))

    def _calibrate_at(self, video: Path, at: float) -> CalibrationResult:
        """Calibrates the court from the recording at one moment."""
        if self.stages.calibrator is not None:
            return self.stages.calibrator(video, at)
        return calibrate.calibrate_video(video, at, self.config)

    def _detect_events(self, *args) -> EventTrack:
        """Runs the event rules (or the injected stand-in)."""
        detector = self.stages.event_detector or events_stage.detect_events
        return detector(*args)

    def _dead_time(self, video: Path, start: float, end: float) -> DeadTimePlan | None:
        """Runs the dead-time pre-pass over the run."""
        reader = self.stages.audio_curve_reader or deadtime_stage.read_onset_curve
        plan = deadtime_stage.plan_dead_time(reader(video), start, end, self.config.dead_time)
        if plan is not None:
            logger.info(
                "Dead-time pre-pass: skipping %.0fs of %.0fs in %d stretch(es).",
                plan.skipped_seconds,
                end - start,
                len(plan.dead),
            )
        return plan

    def _judge_alignment(
        self, video: Path, current: Calibration, candidate: Calibration, start: float, end: float
    ) -> tuple[float | None, float | None]:
        """How well each calibration lies on the court lines of a stretch's frames."""
        if self.stages.alignment_judge is not None:
            return self.stages.alignment_judge(video, current, candidate, start, end)
        count = max(1, self.config.pipeline.alignment_frames)
        step = (end - start) / (count + 1)
        frames = video_stage.frames_at(
            video, [start + step * (k + 1) for k in range(count)], config=self.config.video
        )
        median = court.median_frame([frame.image for frame in frames])
        return (
            calibrate.line_alignment_px(current, median, self.config),
            calibrate.line_alignment_px(candidate, median, self.config),
        )

    def work_folder(self, source: VideoSource, start: float, end: float) -> Path:
        """Names a run's checkpoint folder.

        The video's checksum and the run's range are in the name, so two
        recordings, or two ranges of one, never share checkpoints.

        Args:
            source: The opened recording.
            start: The run's first moment.
            end: Its last moment.

        Returns:
            The folder (not created here).
        """
        base = self.config.pipeline.work_dir or (self.import_config.pending_dir / "tracking_work")
        identity = source.checksum
        if identity is None:
            stat = source.info.path.stat()
            identity = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
        name = f"{_slug(source.info.path.stem)}_{identity[:12]}_{start:.2f}-{end:.2f}"
        return Path(base) / name

    def staged_path(self, video: Path | str, *, date: str, opponent: str, result: str) -> Path:
        """Says where `ingest` will stage (or has staged) this video's match.

        Known before any tracking starts, so a caller can key a background
        job on it and poll `progress_path`. The same rule as
        `review.allocate_pending_name`: the same video lands on the same
        file; a different match against the same opponent that day gets
        a suffixed name.

        Args:
            video: The recording.
            date: ISO-format date of the match.
            opponent: Opponent's name.
            result: Match result, "W" or "L".

        Returns:
            The pending JSON path; it exists only once staged.
        """
        video = Path(video).resolve()
        pending_dir = self.import_config.pending_dir
        probe = MatchRecord(date=date, opponent=opponent, result=result, source_file=str(video))
        return pending_dir / review.allocate_pending_name(probe, pending_dir)

    def progress_path(self, staged: Path) -> Path:
        """Where a run keeps its latest `TrackingProgress`, as JSON.

        Written on every report, atomically, so another process - a web
        server polling a tracking job it started as a subprocess - can
        read how far the run has got.

        Args:
            staged: The path `staged_path` returned.

        Returns:
            `<pending_dir>/tracking_work/<staged name>.progress.json`.
        """
        return self.import_config.pending_dir / "tracking_work" / f"{staged.stem}.progress.json"

    # ------------------------------------------------------------------
    # Setting up a run
    # ------------------------------------------------------------------

    def calibration_moments(self, at: float, run_end: float) -> list[float]:
        """The moments the run's court calibration is tried at, in order.

        `at` first, always (as before retries existed); then each of
        `PipelineConfig.calibrate_retry_seconds` after it whose sampled
        stretch ends by `run_end`.

        Args:
            at: The first moment, `run_start + calibrate_at`.
            run_end: The run's last moment.

        Returns:
            The moments, PTS seconds.
        """
        span = self.config.calibration.median_span_seconds
        moments = [at]
        for offset in self.config.pipeline.calibrate_retry_seconds:
            moment = at + float(offset)
            if offset > 0 and moment + span <= run_end and moment not in moments:
                moments.append(moment)
        return moments

    def _jump_limit(self, calibration: Calibration) -> float:
        """Pixels a court may move and still be the same placement (crept, not jumped)."""
        return jump_limit_px(calibration, self.config.pipeline.max_recalibrate_jump)

    def _auto_calibration(
        self, video: Path, at: float, run_end: float
    ) -> tuple[CalibrationResult, float, list[tuple[float, str]], list[str]]:
        """Calibrates automatically, and confirms the court at another moment.

        The moments `calibration_moments` lists are tried in order. One
        calibration alone is not trusted: straight edges elsewhere in the
        picture can be fitted once by chance, while the court being played
        on is found again and again in the same place. So the calibration
        is used once `PipelineConfig.calibration_confirmations` moments
        (counting itself) found the same placement - within
        `max_recalibrate_jump` of each other - and the earliest of them is
        the one used. When the moments run out first, the placement found
        most often (the earliest on a tie) is used and an UNDETERMINED note
        says it could not be confirmed - unless only one moment fitted the
        run, when there was nothing to confirm against.

        A decoding failure at the first moment is raised as it always was;
        at a later moment it is one more reason, and the next is tried.

        Args:
            video: The recording.
            at: The first moment.
            run_end: The run's last moment.

        Returns:
            (the result used - the last abstention when every moment
            abstained; the moment it came from; every moment before it that
            was not used, as (moment, reason) - all of them when every
            moment abstained; notes for the staged match).
        """
        moments = self.calibration_moments(at, run_end)
        needed = max(1, self.config.pipeline.calibration_confirmations)
        tried: list[tuple[float, str]] = []
        found: list[tuple[float, CalibrationResult]] = []
        result = CalibrationResult(None, "No moment could be tried.")
        moment = at
        chosen = None
        for moment in moments:
            try:
                result = self._calibrate_at(video, moment)
            except video_stage.VideoUnreadableError as error:
                if moment == at:
                    raise
                result = CalibrationResult(
                    None, f"The frames there could not be decoded ({error})."
                )
            if not result.ok:
                logger.warning("Court calibration abstained at %.1fs: %s", moment, result.reason)
                tried.append((moment, str(result.reason)))
                continue
            found.append((moment, result))
            group = self._same_placement(found, result.calibration)
            if len(group) >= needed:
                chosen = group[0]
                break
        notes: list[str] = []
        if chosen is None and found:
            groups = [self._same_placement(found, item[1].calibration) for item in found]
            chosen = max(groups, key=len)[0]
            if len(moments) > 1:
                notes.append(_unconfirmed_note(chosen[0], found, needed))
        if chosen is None:
            return result, moment, tried, notes
        moment, result = chosen
        unused = [
            (
                when,
                f"its court placement was "
                f"{calibrate.drift_px(result.calibration, other.calibration):.0f}px from the "
                "one used, so it was not used",
            )
            for when, other in found
            if when < moment
        ]
        before = sorted([item for item in tried if item[0] < moment] + unused)
        if before:
            logger.info(
                "Court calibrated at %.1fs after %d moment(s) not used from %.1fs on.",
                moment,
                len(before),
                at,
            )
        return result, moment, before, notes

    def _same_placement(
        self, found: Sequence[tuple[float, CalibrationResult]], calibration: Calibration
    ) -> list[tuple[float, CalibrationResult]]:
        """The calibrations found that put the court where `calibration` does."""
        return same_placement(found, calibration, self.config.pipeline.max_recalibrate_jump)

    def _calibration(
        self,
        video: Path,
        source: VideoSource,
        at: float,
        keypoints: ManualKeypoints | None,
        run_end: float | None = None,
    ) -> tuple[Calibration, float, list[tuple[float, str]], list[str]]:
        """Calibrates the court, automatically or from marked keypoints.

        Automatic calibration is tried at `at` and, while it abstains, at
        the later moments `calibration_moments` lists (none past
        `run_end`; no retries when it is None).

        Returns:
            (the calibration; the moment it was made at - `at` for marked
            keypoints; every moment before it not used, as (moment,
            reason); notes for the staged match, see `_auto_calibration`).

        Raises:
            CalibrationFailedError: When the fit abstains at every moment
                tried, giving each moment's reason and what to do.
        """
        size = (source.info.width, source.info.height)
        if keypoints is not None:
            marked = keypoints.image_size or size
            if tuple(marked) != size:
                raise CalibrationFailedError(
                    f"The keypoints were marked on a {marked[0]}x{marked[1]} frame but "
                    f"{video.name} is {size[0]}x{size[1]}. Mark them on a full-size frame of "
                    "this video."
                )
            try:
                result = calibrate.calibrate_from_points(
                    keypoints.points, size, self.config.calibration, keypoints.template_kind
                )
            except ValueError as error:
                raise CalibrationFailedError(str(error)) from error
            if not result.ok:
                raise CalibrationFailedError(
                    f"The keypoints supplied did not give a usable calibration: {result.reason} "
                    "Check each point's name and position against a full-size frame."
                )
            return result.calibration, at, [], []
        end = at if run_end is None else run_end
        result, moment, tried, notes = self._auto_calibration(video, at, end)
        if not result.ok:
            examples = ", ".join(court.keypoint_names("doubles")[:3])
            if len(tried) <= 1:
                why = f"at {at:.1f}s: {result.reason}"
            else:
                why = f"at all {len(tried)} moments tried - " + "; ".join(
                    f"at {when:.1f}s: {reason}" for when, reason in tried
                )
            raise CalibrationFailedError(
                f"Court calibration abstained {why} Re-aim the camera "
                "so both baselines and both sidelines are in view, or mark the court's "
                "keypoints by hand on a full-size frame and pass them as `keypoints` (on the "
                "command line: --keypoints file.json, a JSON object of keypoint name to [x, y] "
                f"pixels, with names such as {examples}; tracking.court.keypoint_names lists "
                "them all)."
            )
        return result.calibration, moment, tried, notes

    def _models(
        self, calibration: Calibration
    ) -> tuple[PersonDetector, PoseEstimator | None, list[str]]:
        """Builds the person detector and pose estimator, noting any fallback."""
        config, stages, notes = self.config, self.stages, []
        person = stages.person_detector
        if person is None:
            try:
                loaded = models.load_person_model(config.models)
                person = players_stage.YoloPersonDetector(
                    loaded.model, config.players, config.models, loaded.source
                )
            except Exception as error:  # noqa: BLE001 - any failure falls back, with a note
                logger.warning("Person model unavailable (%s); using the motion detector.", error)
                person = players_stage.MotionPersonDetector(calibration, config.players)
                notes.append(
                    f"No learned person detector could be loaded ({error}). Players were "
                    "followed by the classic motion detector, which loses a player who stands "
                    "still: expect fewer hits attributed."
                )
        pose = stages.pose_estimator
        if pose is None and stages.use_pose:
            try:
                loaded = models.load_pose_model(config.models)
                pose = strokes_stage.YoloPoseEstimator(
                    loaded.model, config.strokes, config.models, loaded.source
                )
            except Exception as error:  # noqa: BLE001 - any failure falls back, with a note
                logger.warning("Pose model unavailable (%s); strokes from the ball alone.", error)
                notes.append(
                    f"No pose model could be loaded ({error}). Strokes were named from the "
                    "ball alone, so more of them are Unknown."
                )
        return person, pose, notes

    def _kept(
        self, store: CheckpointStore, windows: Sequence[ChunkWindow]
    ) -> tuple[Calibration, _Named, None, list[str], str]:
        """What a re-stage takes from the checkpoints instead of making afresh.

        Returns:
            (the stored calibration, a stand-in carrying the person
            detector's name, no pose estimator, no notes, the name of the
            ball detector the checkpoints were tracked with).

        Raises:
            TrackingError: When the calibration or any chunk is missing.
        """
        calibration = store.load_calibration()
        missing = [window.index for window in windows if not store.has_chunk(window.index)]
        first = None if missing else store.load_chunk(0)
        if calibration is None or first is None:
            raise TrackingError(
                f"Cannot stage again from {store.folder}: "
                + (f"chunk(s) {missing} have no checkpoint" if missing else "it is unreadable")
                + ". Run without restage to track what is missing."
            )
        return calibration, _Named(first.detector_name), None, [], first.ball.source

    def _tracked_pose(self, run: _Run, stored: str | None) -> str | None:
        """The pose estimator a re-stage's checkpoints were tracked with, when it can be shown.

        A re-stage loads no pose model, and the checkpoints do not name
        the one they were tracked with, so its fingerprint would be made
        with no pose estimator and differ from a run tracked with one -
        a false "tracked under earlier settings". Each name the run could
        have had is tried instead: the injected estimator's, the
        configured model's registry name, and that name with the backend
        suffix of the person detector the checkpoints name (both are
        loaded by the same backend, `models._load_yolo`). A name counts
        only when the fingerprint made with it *is* the stored one, which
        also shows that every other setting is unchanged.

        Args:
            run: The re-stage, with no pose estimator.
            stored: The fingerprint the checkpoints were tracked under.

        Returns:
            The name that reproduces `stored`, or None when none does.
        """
        registry = self.config.models.pose_model
        person = run.person.name
        names = [registry]
        if "@" in person:
            names.append(f"{registry}@{person.split('@', 1)[1]}")
        if self.stages.pose_estimator is not None:
            names.insert(0, self.stages.pose_estimator.name)
        return next(
            (
                name
                for name in names
                if self._fingerprint(replace(run, pose=_Named(name))) == stored
            ),
            None,
        )

    def _fingerprint(self, run: _Run) -> str:
        """Identifies the settings a chunk's output depends on."""
        config = self.config
        strokes = config.strokes
        parts = {
            "video": repr(config.video),
            "court": repr(config.court),
            "calibration": repr(config.calibration),
            "players": repr(config.players),
            "ball": repr(config.ball),
            "events": repr(config.events),
            "models": repr(config.models),
            "pose_window": [
                strokes.window_before,
                strokes.window_after,
                strokes.pose_frames,
                strokes.pose_size,
                strokes.crop_pad,
                strokes.min_player_height,
                strokes.min_keypoint_confidence,
            ],
            "person": run.person.name,
            "ball_detector": run.ball_name,
            "pose": None if run.pose is None else run.pose.name,
            "check_drift": config.pipeline.check_drift,
            "recalibrate": [
                config.pipeline.recalibrate,
                config.pipeline.recalibrate_px,
                config.pipeline.max_recalibrate_jump,
            ],
            "dead_time": None if run.dead_time is None else run.dead_time.to_dict(),
        }
        text = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _manifest(self, run: _Run) -> dict:
        """Describes the run, so a later run can tell whether to resume."""
        return {
            "format": CHECKPOINT_FORMAT,
            "video": run.video.name,
            "video_checksum": run.source.checksum,
            "range": [run.start, run.end],
            "plan": [window.to_dict() for window in run.windows],
            "calibration_source": run.calibration_source,
            "fingerprint": self._fingerprint(run),
        }

    def _check_manifest(self, run: _Run, manifest: dict) -> None:
        """Refuses to mix checkpoints from a run with other settings.

        Raises:
            CheckpointMismatchError: When the stored manifest differs and
                chunk checkpoints exist.
        """
        stored = run.store.read_manifest()
        if stored is None:
            return
        differ = sorted(key for key, value in manifest.items() if stored.get(key) != value)
        if not differ:
            return
        if any(run.store.has_chunk(window.index) for window in run.windows):
            raise CheckpointMismatchError(
                f"Checkpoints in {run.store.folder} were made with a different "
                f"{', '.join(differ)}. Pass force=True (--force) to discard them and track "
                "again."
            )
        logger.info("Stale manifest in %s (no chunks yet); replacing it.", run.store.folder)

    # ------------------------------------------------------------------
    # The front door
    # ------------------------------------------------------------------

    def ingest(
        self,
        video: Path | str,
        setup: MatchSetup,
        *,
        date: str,
        opponent: str,
        result: str,
        first_server_by_set: dict[int, str] | None = None,
        tracked_identity: str | None = None,
        start: float | None = None,
        end: float | None = None,
        keypoints: ManualKeypoints | None = None,
        force: bool = False,
        restage: bool = False,
        progress: Callable[[TrackingProgress], None] | None = None,
        **match_overrides: object,
    ) -> Path:
        """Tracks a match video and stages it for review.

        Args:
            video: The fixed-camera recording.
            setup: Names, who started at the near end, and hands.
            date: ISO-format date of the match.
            opponent: Opponent's name.
            result: Match result, "W" or "L".
            first_server_by_set: Optional set_number -> "me"/"opponent"
                ground truth, cross-checked against the reconstruction
                (`quality_check.check_serve_order`).
            tracked_identity: Optional "who I am", cross-checked against
                `setup.host_name`.
            start: First moment to track, seconds on the video's clock;
                the recording's start when omitted.
            end: Last moment to track; its end when omitted.
            keypoints: Court keypoints marked by hand, used instead of
                automatic calibration.
            force: Track again even when the video is already staged, and
                discard its checkpoints.
            restage: Stage again from the checkpoints that exist, without
                tracking anything and without loading a model - even
                when they were tracked under earlier settings. Replaces
                the staged file.
            progress: Called as the run advances.
            **match_overrides: Additional `MatchRecord` fields (e.g.
                energy_rating, pros, cons, player_appearance).

        Returns:
            Path to the staged pending-review JSON file - the existing one,
            untouched, when the video was already staged and `force` is
            not given.

        Raises:
            CalibrationFailedError: When the court cannot be calibrated.
            CheckpointMismatchError: When checkpoints from other settings
                exist and neither `force` nor `restage` is given.
            TrackingError: When `restage` is given and a chunk has no
                checkpoint.
            ValueError: When the range is empty.
            tracking.video.VideoError: When the video cannot be read.
        """
        video = Path(video).resolve()
        staged = self.staged_path(video, date=date, opponent=opponent, result=result)
        name = staged.name
        status = self.progress_path(staged)

        def report(update: TrackingProgress) -> None:
            """Hands progress to the caller and to the progress file."""
            _write_progress(status, update)
            if progress is not None:
                progress(update)

        if staged.exists() and not force and not restage:
            message = f"{video.name} is already staged at {staged}; pass force to track it again."
            logger.info(message)
            report(TrackingProgress("skipped", message=message))
            return staged

        report(TrackingProgress("opening", message=f"Reading {video.name}'s frame timestamps."))
        source = self._load_video(video)
        first, last = float(source.index.pts[0]), float(source.index.pts[-1])
        run_start = first if start is None else max(first, float(start))
        run_end = last if end is None else min(last, float(end))
        if not run_end > run_start:
            raise ValueError(
                f"Nothing to track between {run_start:.2f}s and {run_end:.2f}s: the recording "
                f"runs from {first:.2f}s to {last:.2f}s."
            )
        windows = plan_chunks(run_start, run_end, self.config.pipeline)
        store = CheckpointStore(self.work_folder(source, run_start, run_end))
        if force:
            store.clear()

        report(
            TrackingProgress(
                "calibrating",
                len(windows),
                video_seconds=run_end - run_start,
                message="Calibrating the court.",
            )
        )
        at = run_start + self.config.pipeline.calibrate_at
        calibration_source = keypoints.identity() if keypoints else f"auto@{at:.3f}"
        stored = store.read_manifest()
        calibration = None
        # A run whose first moment abstained was calibrated at a later one;
        # resuming it reuses that calibration (and so keeps its manifest).
        reusable = {calibration_source}
        if keypoints is None:
            reusable |= {f"auto@{m:.3f}" for m in self.calibration_moments(at, run_end)}
        if stored is not None and stored.get("calibration_source") in reusable:
            calibration = store.load_calibration()
            if calibration is not None:
                calibration_source = stored["calibration_source"]
        kept_ball = None
        tried: list[tuple[float, str]] = []
        confirmation: list[str] = []
        if restage:
            calibration, person, pose, notes, kept_ball = self._kept(store, windows)
        else:
            if calibration is None:
                calibration, used, tried, confirmation = self._calibration(
                    video, source, at, keypoints, run_end
                )
                if keypoints is None:
                    calibration_source = f"auto@{used:.3f}"
            person, pose, notes = self._models(calibration)
            note = calibration_moment_note(at, calibration_source, tried)
            if note is not None:
                notes.append(note)
            notes.extend(confirmation)
        plan = None
        if self.config.dead_time.enabled:
            report(
                TrackingProgress(
                    "calibrating",
                    len(windows),
                    video_seconds=run_end - run_start,
                    message="Listening for stretches with no play (dead-time pre-pass).",
                )
            )
            plan = self._dead_time(video, run_start, run_end)
            if plan is None:
                notes.append(
                    "The dead-time pre-pass was asked for but the recording's audio gave it "
                    "nothing to go on, so the whole run was tracked."
                )
        ball_factory = self.stages.ball_detector or (
            lambda cal, fps: ball_stage.MotionBallDetector(cal, self.config.ball, fps)
        )
        if restage:
            calibration_source = (stored or {}).get("calibration_source", calibration_source)
            # A re-stage finds no ball, so it never builds a detector (which
            # could mean loading a model): the staged match records the one
            # the checkpoints were tracked with, and says so if another was
            # asked for.
            asked = (
                ball_stage.MotionBallDetector.name
                if self.stages.ball_detector is None
                else getattr(self.stages.ball_detector, "detector_name", None)
            )
            if self.stages.ball_detector_named and asked is not None and asked != kept_ball:
                notes.append(
                    f"Staged again from checkpoints whose ball was found by {kept_ball}; "
                    f"{asked} was asked for. Staging again cannot change which detector found "
                    f"the ball, so this match records {kept_ball}. Track again (--force) to use "
                    f"{asked}."
                )
        run = _Run(
            video=video,
            source=source,
            start=run_start,
            end=run_end,
            windows=windows,
            store=store,
            calibration=calibration,
            calibration_source=calibration_source,
            person=person,
            pose=pose,
            ball_factory=ball_factory,
            ball_name=(
                kept_ball if restage else ball_factory(calibration, source.info.nominal_fps).name
            ),
            notes=notes,
            dead_time=plan,
        )
        manifest = self._manifest(run)
        run.fingerprint = manifest["fingerprint"]
        if restage:
            then = (stored or {}).get("fingerprint")
            tracked_pose = None if then == run.fingerprint else self._tracked_pose(run, then)
            if tracked_pose is not None:
                run.pose = _Named(tracked_pose)
                manifest = self._manifest(run)
                run.fingerprint = manifest["fingerprint"]
            if then != manifest["fingerprint"]:
                run.notes.append(
                    "Staged again from checkpoints tracked under earlier settings (fingerprint "
                    f"{then} then, {manifest['fingerprint']} now). Everything after tracking - "
                    "the change-of-ends review, segmentation, scoring, these notes - is "
                    "current; what is decided while the video is tracked (how the players are "
                    "told apart, which hits are found, why a kink was discarded) is as it was "
                    "then. Track again to have all of it."
                )
        else:
            self._check_manifest(run, manifest)
            store.write_manifest(manifest)
            store.save_calibration(calibration)

        self._track_all(run, report)
        report(
            TrackingProgress(
                "assembling",
                len(windows),
                len(windows),
                len(run.resumed),
                run_end - run_start,
                run_end - run_start,
                message="Stitching the chunks and reconstructing the points.",
            )
        )
        path = self._stage(
            run,
            setup,
            name,
            date=date,
            opponent=opponent,
            result=result,
            first_server_by_set=first_server_by_set,
            tracked_identity=tracked_identity,
            match_overrides=match_overrides,
        )
        if not self.config.pipeline.keep_checkpoints:
            store.clear()
        report(
            TrackingProgress(
                "staged",
                len(windows),
                len(windows),
                len(run.resumed),
                run_end - run_start,
                run_end - run_start,
                message=f"Staged {path}.",
            )
        )
        return path

    # ------------------------------------------------------------------
    # Tracking, chunk by chunk
    # ------------------------------------------------------------------

    def _track_all(self, run: _Run, report: Callable[[TrackingProgress], None]) -> None:
        """Tracks every chunk without a checkpoint, in order, saving each."""
        total_video = run.end - run.start
        done_video = tracked_video = elapsed = 0.0
        previous: ChunkResult | None = None
        for count, window in enumerate(run.windows, start=1):
            length = window.end - window.start
            cached = run.store.load_chunk(window.index)
            if cached is not None and cached.window == window:
                previous = cached
                run.resumed.add(window.index)
                logger.info("Chunk %d/%d resumed from its checkpoint.", count, len(run.windows))
                message = f"Chunk {count}/{len(run.windows)} resumed from its checkpoint."
            else:
                report(
                    TrackingProgress(
                        "tracking",
                        len(run.windows),
                        count - 1,
                        len(run.resumed),
                        total_video,
                        done_video,
                        elapsed,
                        _eta(elapsed, tracked_video, total_video - done_video),
                        _rate(elapsed, tracked_video),
                        f"Tracking chunk {count}/{len(run.windows)} "
                        f"({chunk_span(window.start, window.end)}).",
                    )
                )
                previous = self._track_chunk(run, window, previous)
                # `_track_chunk` always leaves the chunk's clock in run.timings.
                with run.timings[window.index]["clock"].stage("checkpoint_save"):
                    run.store.save_chunk(previous)
                self._write_chunk_timing(run, window)
                elapsed += previous.seconds
                tracked_video += length
                message = (
                    f"Chunk {count}/{len(run.windows)} tracked in {previous.seconds:.0f}s: "
                    f"{len(previous.hits)} hit(s), {len(previous.bounces)} bounce(s)."
                )
                logger.info(message)
            done_video += length
            report(
                TrackingProgress(
                    "tracking",
                    len(run.windows),
                    count,
                    len(run.resumed),
                    total_video,
                    done_video,
                    elapsed,
                    _eta(elapsed, tracked_video, total_video - done_video),
                    _rate(elapsed, tracked_video),
                    message,
                )
            )
            gc.collect()
        self._write_timing_summary(run)

    def _write_chunk_timing(self, run: _Run, window: ChunkWindow) -> None:
        """Writes a just-saved chunk's timing record, when timing is on."""
        held = run.timings.pop(window.index, None)
        if held is None or not self.config.pipeline.record_timing:
            return
        try:
            record = timing_stage.chunk_timing(held.pop("clock"), **held)
            timing_stage.write_json(run.store.timing_path(window.index), record)
        except Exception as error:  # noqa: BLE001 - timing never stops a run
            logger.warning("Could not write chunk %d's timing: %s", window.index, error)

    def _write_timing_summary(self, run: _Run) -> None:
        """Adds up every chunk timing record in the work folder into the run's.

        Chunks resumed from checkpoints are included when their record
        exists, so a resumed run's totals are the whole run's so far.
        """
        self.last_timing = None
        if not self.config.pipeline.record_timing:
            return
        try:
            paths = [run.store.timing_path(w.index) for w in run.windows]
            summary = timing_stage.summarize(
                timing_stage.read_records(p for p in paths if p.is_file())
            )
            if summary is None:
                return
            timing_stage.write_json(run.store.timing_summary_path, summary)
        except Exception as error:  # noqa: BLE001 - timing never stops a run
            logger.warning("Could not write the run's timing summary: %s", error)
            return
        self.last_timing = summary
        logger.info(timing_stage.summary_line(summary))

    def _track_chunk(
        self, run: _Run, window: ChunkWindow, previous: ChunkResult | None
    ) -> ChunkResult:
        """Tracks one chunk: players, ball, events and poses.

        Each stage's wall and CPU time is added up on a `timing.StageClock`
        (handed to `_track_all` through `run.timings`), and - with
        `PipelineConfig.save_candidates` - every input of linking and the
        event rules is written to the chunk's candidate sidecar
        (`tracking.replay`). Neither changes what is tracked.
        """
        config = self.config
        began = time.perf_counter()
        clock = timing_stage.StageClock()
        current = run.calibration
        if previous is not None and previous.calibration is not None:
            current = previous.calibration
        with clock.stage("calibration"):
            check = self._chunk_calibration(run, window, current)
        calibration = check.calibration
        players_span = clock.stage("players")
        ball_span = clock.stage("ball_detector")
        scene_span = clock.stage("scene")
        with players_span:
            if previous is None:
                tracker = PlayerTracker(run.person, calibration, config.players)
            else:
                tracker = PlayerTracker.resume(previous.tracker_state, run.person)
                tracker.recalibrate(calibration)
        with ball_span:
            detector = run.ball_factory(calibration, run.source.info.nominal_fps)
            stream = CandidateStream(detector)
        sampler = SceneSampler(calibration, config.ball.scene_sample_stride)
        plan = run.dead_time
        found = []
        core = state = swaps = judged = None
        owned: list[float] = []
        skipped = 0
        decoded = 0
        live = True
        frames = clock.timed_iter(
            "decode",
            self._frames(run.video, window.read_start, window.read_end, run.source.index),
        )
        for frame in frames:
            decoded += 1
            mine = window.owns(frame.pts)
            if mine:
                owned.append(frame.pts)
            if plan is not None and not plan.is_active(frame.pts):
                skipped += mine
                if live:
                    # No frame difference is taken across a skipped stretch.
                    with ball_span:
                        found.extend(stream.finish())
                        stream = CandidateStream(detector)
                    live = False
                continue
            live = True
            if frame.pts >= window.start:
                with players_span:
                    if not mine and core is None:
                        core, state, swaps, judged = _hand_over(tracker)
                    tracker.update(frame)
                if core is None:
                    with scene_span:
                        sampler.add(frame.image)
            with ball_span:
                found.extend(stream.push(frame))
        with ball_span:
            found.extend(stream.finish())
        with players_span:
            if core is None:
                core, state, swaps, judged = _hand_over(tracker)
            after = tracker.take_observations()
            before = (
                ((), (), ())
                if previous is None
                else (
                    tuple(o for o in previous.near if o.pts >= window.read_start),
                    tuple(o for o in previous.far if o.pts >= window.read_start),
                    tuple(t for t in previous.detector_times if t >= window.read_start),
                )
            )
            inputs = replay_stage.PlayerInputs(
                near=before[0] + core.near + after.near,
                far=before[1] + core.far + after.far,
                swaps=tuple(tracker.swaps),
                detector_times=before[2] + core.detector_times + after.detector_times,
                source=tracker.detector_name,
            )
            local = players_stage.label_tracks(
                near=inputs.near,
                far=inputs.far,
                swaps=tracker.swaps,
                detector_times=inputs.detector_times,
                source=inputs.source,
                config=config.players,
            )
        with clock.stage("linking"):
            ball = link_candidates(
                found,
                calibration.image_size,
                calibration,
                local,
                config.ball,
                source=detector.name,
                scene=sampler.result(),
            )
        packed = None
        if config.pipeline.save_candidates:
            try:
                with clock.stage("candidates_save"):
                    packed = replay_stage.pack_candidates(found)
            except Exception as error:  # noqa: BLE001 - a sidecar never stops a run
                logger.warning("Could not pack chunk %d's candidates: %s", window.index, error)
                packed = None
        del found
        with clock.stage("audio"):
            audio = self._audio(run.video, window.read_start, window.read_end)
        with clock.stage("events"):
            events = self._detect_events(ball, local, calibration, audio, config.events)
        margin = config.pipeline.stitch_margin_seconds
        hits = tuple(h for h in events.hits if window.keeps(h.pts, margin))
        with clock.stage("poses"):
            poses = self._poses(run, events, {pose_key(h.pts) for h in hits}, local)
        sidecar = self._save_candidates(
            run, window, clock, packed, detector.name, calibration, inputs, audio
        )
        run.timings[window.index] = {
            "clock": clock,
            "index": window.index,
            "window": window.to_dict(),
            "frames_decoded": decoded,
            "frames_owned": len(owned),
            "ball_detector": detector.name,
            "providers": timing_stage.onnx_providers(detector),
            "candidates": sidecar,
        }
        expected, holes = decode_holes(
            run.source.index, window, owned, config.pipeline.decode_hole_frames
        )
        return ChunkResult(
            window=window,
            hits=hits,
            bounces=tuple(b for b in events.bounces if window.keeps(b.pts, margin)),
            nets=tuple(n for n in events.nets if window.keeps(n.pts, margin)),
            ball=CompactBallTrack.from_track(
                events.ball, keep=window.owns, segment_offset=window.index * _SEGMENT_STRIDE
            ),
            near=core.near,
            far=core.far,
            detector_times=core.detector_times,
            rejected_people=core.rejected_people,
            swaps=swaps,
            poses=poses,
            scene=sampler.result(),
            # Counted over this chunk's own stretch, as `discards` is, so
            # the overlap is not counted twice across chunks.
            discarded_kinks=(
                sum(1 for d in events.discards if window.owns(d.pts))
                if events.discards and len(events.discards) == events.discarded_kinks
                else events.discarded_kinks
            ),
            discards=tuple(d for d in events.discards if window.owns(d.pts)),
            drift_px=check.drift_px,
            drift_checked=check.checked,
            seconds=time.perf_counter() - began,
            tracker_state=state,
            detector_name=tracker.detector_name,
            calibration=calibration,
            recalibrated=check.recalibrated,
            alignment_px=check.alignment_px,
            jump_px=check.jump_px,
            decoded_frames=len(owned),
            expected_frames=expected,
            decode_holes=holes,
            skipped_frames=skipped,
            swap_candidates=judged,
        )

    def _save_candidates(
        self,
        run: _Run,
        window: ChunkWindow,
        clock: timing_stage.StageClock,
        packed: dict | None,
        ball_source: str,
        calibration: Calibration,
        inputs: replay_stage.PlayerInputs,
        audio: AudioOnsets | None,
    ) -> dict | None:
        """Writes (or, when switched off, removes) a chunk's candidate sidecar.

        A failure to write is logged, never fatal: the sidecar is for
        experiments, the checkpoint is what the run needs.

        Returns:
            Frame and candidate counts and the file's size, or None when
            none was written.
        """
        path = run.store.candidates_path(window.index)
        if packed is None:
            # A stale sidecar from an earlier tracking of this chunk must not
            # outlive it.
            path.unlink(missing_ok=True)
            return None
        try:
            with clock.stage("candidates_save"):
                size = replay_stage.save_sidecar(
                    path,
                    packed,
                    window=window,
                    video_checksum=run.source.checksum,
                    fingerprint=run.fingerprint,
                    ball_source=ball_source,
                    image_size=calibration.image_size,
                    players=inputs,
                    audio=audio,
                    config=self.config,
                )
        except Exception as error:  # noqa: BLE001 - a sidecar never stops a run
            logger.warning("Could not write chunk %d's candidates: %s", window.index, error)
            path.unlink(missing_ok=True)
            return None
        return {
            "frames": int(len(packed["frame"])),
            "candidates": int(len(packed["x"])),
            "sidecar_bytes": size,
        }

    def _poses(
        self,
        run: _Run,
        events: EventTrack,
        wanted: set[float],
        local: PlayerTracks,
    ) -> dict[float, tuple[PoseSample, ...]]:
        """Estimates poses around the chunk's kept hits, decoding only near them."""
        if run.pose is None or not wanted:
            return {}
        # Every kept hit is a shot, so `shots` is never empty here.
        shots = tuple(s for s in events.shots if pose_key(s.hit.pts) in wanted)
        strokes = self.config.strokes
        spans: list[list[float]] = []
        for shot in sorted(shots, key=lambda s: s.hit.pts):
            low = max(run.start, shot.hit.pts - strokes.window_before - 0.05)
            high = min(run.end, shot.hit.pts + strokes.window_after + 0.05)
            if spans and low <= spans[-1][1] + 1.0:
                spans[-1][1] = max(spans[-1][1], high)
            else:
                spans.append([low, high])
        frames = chain.from_iterable(
            self._frames(run.video, low, high, run.source.index) for low, high in spans
        )
        found = strokes_stage.estimate_poses(
            frames, replace(events, shots=shots), local, run.pose, strokes
        )
        by_index = {shot.index: pose_key(shot.hit.pts) for shot in shots}
        return {by_index[index]: samples for index, samples in found.items()}

    def _chunk_calibration(
        self, run: _Run, window: ChunkWindow, current: Calibration
    ) -> ChunkCalibration:
        """Re-calibrates at a chunk's start; adopts the result if it fits better.

        The run's first chunk keeps the run's calibration. Every later one
        is re-calibrated (when `check_drift`); `drift_px` is measured
        against the run's own calibration. When the court has moved
        further than `recalibrate_px` from the calibration in use, both
        are laid over frames from the middle of the chunk and the one
        whose lines sit closer to the painted lines is used - so a wrong
        re-calibration is never adopted just for being new. A court moved
        further than `max_recalibrate_jump` (of the image diagonal) is not
        the camera creeping but another placement - most often another
        court's lines - and is refused without being judged: line
        alignment counts only the part of a court inside the frame, so a
        small wrong court in a corner can line up as well as the right
        one (2026-08-18 part 2: adopted at 2550 s on 2.07 -> 2.02 px after
        a 567 px jump).
        """
        pipeline = self.config.pipeline
        if not pipeline.check_drift or window.index == 0:
            return ChunkCalibration(current, None, False)
        try:
            result = self._calibrate_at(run.video, window.start)
        except video_stage.VideoError as error:
            logger.warning("Re-calibration at %.1fs failed: %s", window.start, error)
            return ChunkCalibration(current, None, True)
        if not result.ok:
            return ChunkCalibration(current, None, True)
        candidate = result.calibration
        drift = calibrate.drift_px(run.calibration, candidate)
        moved = calibrate.drift_px(current, candidate)
        if not pipeline.recalibrate or moved <= pipeline.recalibrate_px:
            return ChunkCalibration(current, drift, True)
        if pipeline.max_recalibrate_jump is not None:
            limit = pipeline.max_recalibrate_jump * math.hypot(*current.image_size)
            if moved > limit:
                logger.warning(
                    "Chunk at %.0fs: a re-calibration put the court %.0fpx from the one in use "
                    "(limit %.0fpx) - a different placement, not creep; kept the calibration "
                    "in use.",
                    window.start,
                    moved,
                    limit,
                )
                return ChunkCalibration(current, drift, True, jump_px=moved)
        try:
            before, after = self._judge_alignment(
                run.video, current, candidate, window.start, window.end
            )
        except video_stage.VideoError as error:
            logger.warning("Could not judge the re-calibration at %.1fs: %s", window.start, error)
            return ChunkCalibration(current, drift, True, False, (None, None))
        adopt = before is not None and after is not None and after < before
        logger.info(
            "Chunk at %.0fs: court moved %.1fpx; line alignment %s -> %s px; %s.",
            window.start,
            moved,
            before,
            after,
            "re-calibrated" if adopt else "kept the calibration in use",
        )
        return ChunkCalibration(
            candidate if adopt else current, drift, True, adopt, (before, after)
        )

    # ------------------------------------------------------------------
    # One match from the chunks, staged
    # ------------------------------------------------------------------

    def _stage(
        self,
        run: _Run,
        setup: MatchSetup,
        name: str,
        *,
        date: str,
        opponent: str,
        result: str,
        first_server_by_set: dict[int, str] | None,
        tracked_identity: str | None,
        match_overrides: dict,
    ) -> Path:
        """Stitches the chunks, assembles, reconstructs and stages the match."""
        config = self.config
        chunks = [run.store.load_chunk(window.index) for window in run.windows]
        missing = [w.index for w, chunk in zip(run.windows, chunks) if chunk is None]
        if missing:
            raise TrackingError(
                f"Chunk checkpoint(s) {missing} in {run.store.folder} could not be read back; "
                "run again to track them."
            )
        stitched = merge_chunks(chunks, config.pipeline, config.events, config.players)
        audio = self._match_audio(run)
        events, tracked = self._assemble(run, stitched, setup, audio)
        # Who is who is checked against the serving pattern once the
        # points exist; if that moves or adds a change of ends, everyone
        # is named again and the match assembled again.
        ends = ends_stage.review_ends(
            stitched.players.swaps,
            chunks[-1].swap_candidates,
            [
                ends_stage.ServedPoint(a.start, a.end, a.server_side, a.server, a.fault)
                for a in tracked.segmentation.attempts
                if a.kind != EXCLUDED
            ],
            config.ends,
        )
        if ends.changed:
            stitched = relabel_players(stitched, ends.swaps, config.events, config.players)
            events, tracked = self._assemble(run, stitched, setup, audio)
        reconstruction = reconstruct.reconstruct_all(
            tracked.export.shots, setup.host_name, **assemble_stage.RECONSTRUCTION
        )
        by_point = reconstruct.group_shots_by_point(tracked.export.shots)
        blocks = tracked.point_blocks(reconstruction)
        for set_record in reconstruction.sets:
            for point in set_record.points:
                # Reconstruction already flags every point; a tracked point
                # is a guess from pixels, so this is stated, not assumed.
                point.needs_review = True
                point.tracking = blocks.get(point.source_point_number)
                if first_serve_unknown(point.tracking):
                    point.first_serve_in = None
        # Reconstruction has to give every point a winner and tallies its
        # sets from them. The tracker does not: a point it is not
        # confident of is staged with no winner, and the games and sets
        # are the ones the serving pattern (and the entered score) give.
        sets, score = stage_sets(reconstruction.sets, tracked, setup.host_player)
        confident = {
            point.source_point_number
            for one in sets
            for point in one.points
            if point.point_won is not None
        }
        record = MatchRecord(
            date=date,
            opponent=opponent,
            result=result,
            source_file=str(run.video),
            sets=sets,
            shot_pattern_summary=shot_patterns(reconstruction.points, by_point, confident),
            **match_overrides,
        )
        playing = [a for a in tracked.segmentation.attempts if a.kind != EXCLUDED]
        crisp = self._crispness(run)
        advice = retraining_advice(
            events.ball,
            [(a.start - 0.5, a.end + 1.5) for a in playing],
            tracked.segmentation.events.quality(),
            stitched.scene,
            config.retraining,
            conditions_stage.load_reference(config.retraining.reference_path),
            (run.source.info.width, run.source.info.height),
            run.source.info.nominal_fps,
            crisp.median,
        )
        record.tracking = self._block(run, chunks, setup, tracked, stitched, advice)
        record.tracking["ends"] = ends.to_dict()
        record.tracking["crispness"] = crisp.to_dict()
        span = config.pipeline.drift_probe_span_seconds
        looks = self._drift_probes(run, chunks)
        record.tracking["drift_probes"] = drift_stage.drift_block(looks, span)
        record.tracking["discards"] = discards_block(
            stitched.events, [(a.start, a.end) for a in playing], config.pipeline
        )
        importer = SwingVisionImportPipeline(self.import_config)
        reconstruction_notes = importer._build_import_notes(
            record,
            [],
            tracked.export.settings,
            reconstruction,
            first_server_by_set,
            tracked_identity,
        )
        notes = self._notes(run, chunks, tracked, stitched, advice)
        notes.extend(drift_stage.drift_notes(looks, span))
        notes.extend(no_point_notes(len(playing), len(stitched.events.hits)))
        notes.extend(no_play_notes(run.video.name, len(playing), len(stitched.events.hits)))
        info = run.source.info
        upright = orientation_notes(run.video.name, info.width, info.height, len(playing))
        if audio is None:
            # Silent otherwise: the robustness bench's muted clip staged with
            # no word that the sound the hit timing leans on was missing.
            notes.append(
                f"{run.video.name} has no sound the tracker could read, so hits were timed from "
                "the picture alone and no ball strike or serve could be heard: expect more hits "
                "mistimed or missed, and more play taken for warm-up."
            )
        record.tracking["score"] = score
        record.tracking["scoring"] = asdict(config.scoring)
        score = score_notes(setup.score, score, tracked.review.structure)
        # What could not be determined comes straight after the headline.
        record.import_notes = (
            notes[:1] + upright + score + list(ends.notes) + notes[1:] + reconstruction_notes
        )
        record.pending_name = name
        path = review.save_pending(record, self.import_config.pending_dir)
        logger.info(
            "Staged %s vs %s at %s: %d shot rows, %d point(s), all need review",
            date,
            opponent,
            path,
            len(tracked.export.shots),
            sum(len(s.points) for s in record.sets),
        )
        return path

    def _crispness(self, run: _Run) -> conditions_stage.CrispnessReading:
        """Measures frame-to-frame crispness on bursts spread over the run.

        Done at staging from the video, so a re-stage measures it too.
        """
        retraining = self.config.retraining
        seconds = retraining.crispness_burst_seconds
        count = max(0, retraining.crispness_bursts)
        span = max(0.0, run.end - run.start - seconds)
        starts = [run.start + span * (k + 0.5) / count for k in range(count)]
        return conditions_stage.sample_crispness(
            run.video, starts, seconds, self.config.video, reader=self.stages.staging_reader
        )

    def _drift_probes(
        self, run: _Run, chunks: Sequence[ChunkResult]
    ) -> list[drift_stage.DriftProbe]:
        """Looks inside every chunk for a court that moved (`tracking.drift`).

        Warn-only: the calibrations in use are compared, never replaced.
        """
        pipeline = self.config.pipeline
        span = pipeline.drift_probe_span_seconds

        def read(at: float) -> np.ndarray:
            """The first frame at or after a moment."""
            if self.stages.staging_reader is None:
                return video_stage.frame_at(run.video, at, config=self.config.video).image
            for image in self.stages.staging_reader(run.video, at, at + 0.5):
                return image
            raise video_stage.VideoUnreadableError(f"no frame at {at:.1f}s")

        def opening(window: ChunkWindow, in_use: Calibration) -> Callable[[], float | None]:
            """The calibration in use on the chunk's opening frames, measured once."""
            kept: list[float | None] = []

            def measure() -> float | None:
                """Reads the opening frames the first time it is asked."""
                if not kept:
                    times = drift_stage.frame_times(window.start, span, pipeline.drift_probe_frames)
                    try:
                        frame = drift_stage.look(read, times)
                    except video_stage.VideoError:
                        kept.append(None)
                    else:
                        kept.append(calibrate.line_alignment_px(in_use, frame, self.config))
                return kept[0]

            return measure

        found = []
        for chunk in chunks:
            window = chunk.window
            in_use = chunk.calibration or run.calibration
            start = opening(window, in_use)
            since = window.start
            moments = drift_stage.probe_moments(
                window.start, window.end, run.end, pipeline.drift_probe_seconds, span
            )
            for at in moments:
                times = drift_stage.frame_times(at, span, pipeline.drift_probe_frames)
                try:
                    frame = drift_stage.look(read, times)
                except video_stage.VideoError as error:
                    probe = drift_stage.DriftProbe(
                        window.index, since, at, drift_stage.UNJUDGED, reason=str(error)
                    )
                else:
                    probe = drift_stage.judge_probe(
                        frame, in_use, chunk=window.index, since=since, at=at,
                        config=self.config, start=start,
                    )  # fmt: skip
                found.append(probe)
                since = at
        return found

    def _assemble(
        self, run: _Run, stitched: StitchedMatch, setup: MatchSetup, audio: AudioOnsets | None
    ) -> tuple[EventTrack, TrackedMatch]:
        """Names the strokes and assembles the match from the stitched events."""
        config = self.config
        stroke_config = setup.stroke_config(config.strokes)
        labels = strokes_stage.classify_strokes(
            stitched.events,
            stitched.players,
            stitched.poses,
            self.stages.stroke_classifier,
            stroke_config,
        )
        events = strokes_stage.apply_strokes(stitched.events, labels, stroke_config)
        # Unseen landings, from the ball's flight; kept on the run, since a
        # change of ends re-assembles the same shots.
        landings = landing_stage.estimate_shots(
            events, run.calibration, config.landing, run.landings
        )
        tracked = assemble_stage.assemble(
            events,
            labels,
            setup,
            players=stitched.players,
            calibration=run.calibration,
            config=config,
            tracking_start=run.start,
            audio=audio,
            landings=landings,
            light_hold=landing_stage.held_light(
                stitched.scene,
                conditions_stage.load_reference(config.retraining.reference_path),
                config.retraining,
                config.landing,
            ),
        )
        return events, tracked

    def _notes(
        self,
        run: _Run,
        chunks: list[ChunkResult],
        tracked: TrackedMatch,
        stitched: StitchedMatch,
        advice: RetrainingAdvice,
    ) -> list[str]:
        """The tracker's import notes, most important first."""
        config = self.config.pipeline
        first, last = float(run.source.index.pts[0]), float(run.source.index.pts[-1])
        notes = [
            f"Staged by the independent tracker from {run.video.name}, not from a SwingVision "
            "export: every shot is a guess from pixels, and every point needs review."
        ]
        if run.start > first + 0.5 or run.end < last - 0.5:
            notes.append(
                f"Only {run.start:.0f}-{run.end:.0f}s of the {last - first:.0f}s recording was "
                f"tracked. The score is counted from 0-0 at {run.start:.0f}s, so set and game "
                "numbers are not the match's."
            )
        if advice.note is not None:
            notes.append(advice.note)
        setup = calibrate.setup_advice(run.calibration.quality, self.config.calibration)
        notes.append(setup.note())
        # The setup note says what these calibration warnings say, and more.
        covered = {w for w in run.calibration.quality.warnings if "far baseline" in w}
        notes.extend(note for note in tracked.notes if note not in covered)
        notes.extend(run.notes)
        if len(run.windows) > 1:
            report = stitched.report
            notes.append(
                f"Tracked in {len(run.windows)} chunks of up to {config.chunk_seconds:.0f}s, "
                f"each read with {config.overlap_seconds:.0f}s of overlap; {report.matched} "
                "event(s) seen by both chunks at a shared edge were kept once, "
                f"{report.dropped_unowned} seen only by the chunk with less context were left "
                "out."
            )
        notes.extend(_drift_notes(chunks, config))
        notes.extend(_footage_notes(run, chunks, tracked, self.config))
        return notes

    def _block(
        self,
        run: _Run,
        chunks: list[ChunkResult],
        setup: MatchSetup,
        tracked: TrackedMatch,
        stitched: StitchedMatch,
        advice: RetrainingAdvice,
    ) -> dict:
        """The match-level `tracking` block for the staged JSON."""
        info = run.source.info
        config = self.config.pipeline
        described = [
            {
                **chunk.window.to_dict(),
                "seconds": round(chunk.seconds, 2),
                "resumed": chunk.window.index in run.resumed,
                "drift_px": chunk.drift_px,
                "recalibrated": chunk.recalibrated,
                "alignment_px": None if chunk.alignment_px is None else list(chunk.alignment_px),
                "jump_px": chunk.jump_px,
                "decoded_frames": chunk.decoded_frames,
                "expected_frames": chunk.expected_frames,
                "decode_holes": [list(hole) for hole in chunk.decode_holes],
                "skipped_frames": chunk.skipped_frames,
            }
            for chunk in chunks
        ]
        classifier = self.stages.stroke_classifier
        block = TrackingBlock.from_dict(tracked.tracking_block()).to_dict()
        block.update(
            {
                "producer": PRODUCER,
                "pipeline": SOURCE,
                "video": {
                    "path": str(run.video),
                    "name": run.video.name,
                    "checksum": run.source.checksum,
                    "width": info.width,
                    "height": info.height,
                    "nominal_fps": info.nominal_fps,
                    "duration": info.duration,
                    "start_time": info.start_time,
                    "frame_count": info.frame_count,
                    "is_vfr": info.is_vfr,
                },
                "clock": {
                    "kind": "pts",
                    "offset_seconds": 0.0,
                    "note": "video_time is the video's own presentation time: pass "
                    "tracking.assemble.video_clock_offset as verify_footage's clock_offset.",
                },
                "range": [run.start, run.end],
                "settings": {"host_name": setup.host_name, "guest_name": setup.guest_name},
                "setup": asdict(setup),
                "shots": [asdict(row) for row in tracked.export.shots],
                "calibration": run.calibration.to_dict(),
                "scene": None if stitched.scene is None else stitched.scene.to_dict(),
                "retraining": advice.to_dict(),
                "camera_setup": calibrate.setup_advice(
                    run.calibration.quality, self.config.calibration
                ).to_dict(),
                "dead_time": None if run.dead_time is None else run.dead_time.to_dict(),
                "frame_gaps": [
                    [round(a, 4), round(b, 4)]
                    for a, b in _frame_gaps(
                        run.source.index, run.start, run.end, self.config.ball.max_gap_seconds
                    )[1]
                ][:500],
                "models": {
                    "person": run.person.name,
                    "pose": None if run.pose is None else run.pose.name,
                    "ball": run.ball_name,
                    "strokes": "rule-strokes" if classifier is None else classifier.name,
                },
                "run": {
                    "chunk_seconds": config.chunk_seconds,
                    "overlap_seconds": config.overlap_seconds,
                    "work_folder": str(run.store.folder),
                    "chunks": described,
                    "stitch": stitched.report.to_dict(),
                    "notes": list(run.notes),
                    "calibration_source": run.calibration_source,
                },
            }
        )
        return block


def jump_limit_px(calibration: Calibration, fraction: float | None) -> float:
    """Pixels a court may move in the picture and still be the same placement.

    Shared by the run's calibration confirmation and the pre-match camera
    check (`setup_check`), so both judge "the same court" by one rule.

    Args:
        calibration: The calibration the distance is measured from.
        fraction: `PipelineConfig.max_recalibrate_jump`, a fraction of the
            image diagonal; None means any distance.

    Returns:
        The limit in pixels (infinite when `fraction` is None).
    """
    return math.inf if fraction is None else fraction * math.hypot(*calibration.image_size)


def same_placement(
    found: Sequence[tuple[object, CalibrationResult]],
    calibration: Calibration,
    fraction: float | None,
) -> list[tuple[object, CalibrationResult]]:
    """The calibrations found that put the court where `calibration` does.

    "The same" means every in-frame court keypoint within `jump_limit_px`
    (`calibrate.drift_px`) - the rule the run's calibration confirmation
    (`PipelineConfig.calibration_confirmations`) groups moments by.

    Args:
        found: (label, successful result) pairs, in the order tried.
        calibration: The placement to compare with.
        fraction: `PipelineConfig.max_recalibrate_jump`.

    Returns:
        The pairs placing the court there, in their original order.
    """
    limit = jump_limit_px(calibration, fraction)
    return [
        item for item in found if calibrate.drift_px(calibration, item[1].calibration) <= limit
    ]


def _unconfirmed_note(
    used: float,
    found: Sequence[tuple[float, CalibrationResult]],
    needed: int,
) -> str:
    """The UNDETERMINED note for a court calibration no other moment confirmed."""
    calibration = next(result.calibration for when, result in found if when == used)
    others = [
        f"{when:.1f}s ({calibrate.drift_px(calibration, result.calibration):.0f}px away)"
        for when, result in found
        if when != used
    ]
    elsewhere = (
        "the other moments that calibrated put the court elsewhere: " + ", ".join(others)
        if others
        else "every other moment tried abstained"
    )
    return (
        f"UNDETERMINED: the court calibration from {used:.1f}s could not be confirmed - "
        f"{needed} moment(s) finding the same placement were wanted, and {elsewhere}. It may "
        "be another court's lines or other straight edges rather than the court being played "
        "on. Look at the calibration over a frame before trusting positions, bounces or line "
        "calls; if it is wrong, track again from marked court keypoints."
    )


def calibration_moment_note(
    at: float, calibration_source: str, tried: Sequence[tuple[float, str]]
) -> str | None:
    """Says so when the court was calibrated later than the first moment tried.

    Args:
        at: The first moment tried, PTS seconds.
        calibration_source: The run's calibration source ("auto@<seconds>"
            for automatic calibration, "manual:..." for marked keypoints).
        tried: Each abstention before the moment used, as (moment, reason);
            empty when a resumed run reused its stored calibration.

    Returns:
        The note, or None when the first moment was used or the court was
        calibrated from marked keypoints.
    """
    if not calibration_source.startswith("auto@"):
        return None
    used = float(calibration_source.split("@", 1)[1])
    if abs(used - at) < 1e-3:
        return None
    if tried:
        why = "It abstained " + "; ".join(f"at {when:.1f}s: {reason}" for when, reason in tried)
    else:
        why = (
            f"It had abstained at {at:.1f}s when this run began; the reasons were logged then"
        )
    return (
        f"The court was calibrated from {used:.1f}s, not {at:.1f}s. {why}. Every chunk was "
        "tracked with the calibration from the later moment."
    )


def no_point_notes(points: int, hits: int) -> list[str]:
    """Says so when hits were seen but not one point was found among them.

    On the robustness bench a blurred and a 540p copy of a 12-shot rally
    each lost the serve, so the whole rally was set aside as warm-up and
    staged with no warning beyond a count of excluded hits.

    Args:
        points: Serve attempts kept as play.
        hits: Hits found in the run.

    Returns:
        One note, or none.
    """
    if points or not hits:
        return []
    return [
        f"No point was found although {hits} hit(s) were: every serve was missed, so the play "
        "was set aside as warm-up and ball tracking could not be checked. If this stretch is "
        "match play, the footage is too hard for the tracker here - check it by eye."
    ]


def no_play_notes(video: str, points: int, hits: int) -> list[str]:
    """Says so when a run found no hit and no point at all.

    `no_point_notes` covers hits with no point among them; with no hit
    either, a run staged an empty match and finished without a word about
    it (seen on a synthetic upright clip whose calibration was accepted).

    Args:
        video: The video's file name.
        points: Serve attempts kept as play.
        hits: Hits found in the run.

    Returns:
        One note, or none.
    """
    if points or hits:
        return []
    return [
        f"Nothing in {video} was read as play: no hit and no point was found, so this staged "
        "match is empty. Check by eye that the recording shows a match - the whole court from "
        "behind the middle of a baseline, phone on its side (landscape), the ball visible - "
        "and that the right stretch of it was tracked. If it does, the footage is too hard for "
        "the tracker; record again after a camera check."
    ]


def orientation_notes(video: str, width: int, height: int, points: int) -> list[str]:
    """Says so when the recording is upright (taller than wide).

    Nothing is refused or re-judged here: court detection and calibration
    are as they were. The tracker was built and measured on landscape
    recordings only, and it accepted a calibration on a synthetic upright
    clip that then gave no point - so an upright run is named, with what
    to do, rather than left to look like any other.

    Args:
        video: The video's file name.
        width: Frame width as displayed (after the container's rotation).
        height: Frame height as displayed.
        points: Serve attempts kept as play.

    Returns:
        One note for an upright recording, else none.
    """
    if height <= width:
        return []
    found = "" if points else " No point was found in it."
    return [
        f"{video} is upright (portrait, {width}x{height}).{found} The tracker was built and "
        "checked only on recordings with the phone on its side: upright, the court's width "
        "does not fit across the picture, so the calibration and everything placed with it "
        "are unproven here - treat what was found with more doubt than usual. Record in "
        "landscape, from behind the middle of a baseline."
    ]


def first_serve_unknown(block: Mapping | None) -> bool:
    """Whether a point's first serve cannot be called in or out.

    Reconstruction reads every attempt folded into a point as a
    first-serve fault. The tracker knows better for some of them
    (`segment.Attempt.fault_kind`): an attempt after which play went on,
    or whose serve was not seen, may have been a let or a replayed point.

    Args:
        block: The point's `tracking` block, or None.

    Returns:
        True when attempts were folded into the point and every one of
        them is "unclear" - no clear fault among them.
    """
    kinds = []
    folded = (block or {}).get("folded_fault")
    while folded:
        kinds.append(folded.get("fault_kind"))
        folded = folded.get("folded_fault")
    return bool(kinds) and all(kind == segment_stage.FAULT_UNCLEAR for kind in kinds)


def stage_sets(
    reconstructed: Sequence[SetRecord], tracked: TrackedMatch, host: str
) -> tuple[list[SetRecord], dict]:
    """Stages the points in the games and sets the rules found, winners only where called.

    Each reconstructed point is put in the game and set
    `tracked.review.structure` gives it. A point whose winner call is
    not "confident" (`assemble.WinnerCall`) is staged with **no winner
    and no ending type** - `point_won` and `point_end_type` are None -
    for a person to fill in during review; its suggestion, if any,
    stays in its `tracking` block.

    A set's games are the entered score's when one was entered and
    fitted. Otherwise they count only the games whose winner is known,
    and the returned block says so and how many are not.

    Args:
        reconstructed: The sets `reconstruct` made of the tracker's rows
            (used for the points, not for their boundaries or tallies).
        tracked: The assembled match, with its structure and calls.
        host: Which tracked person the host is.

    Returns:
        (the sets to stage, the `tracking["score"]` block: per set its
        games, how its tally was obtained - "entered" or
        "known_winners" - and each game's winner, "host", "guest" or
        None).
    """
    structure = tracked.review.structure
    points = {p.source_point_number: p for one in reconstructed for p in one.points}
    winners = {verdict.keys: verdict.winner for verdict in tracked.review.verdicts}
    sets, described = [], []
    for number, span in enumerate(structure.sets, start=1):
        games = structure.games[span.first : span.stop]
        staged, game_winners = [], []
        for game_number, game in enumerate(games, start=1):
            # Reconstruction and the structure are built from the same
            # attempts, so every key has its point; were one ever
            # missing it is left out here rather than made up.
            keys = [key for key in game.keys if key in points]
            for point_number, key in enumerate(keys, start=1):
                point = points[key]
                point.game_number, point.point_number = game_number, point_number
                point.is_tiebreak_game = game.tiebreak
                if tracked.endings[key]["call"] != assemble_stage.CONFIDENT:
                    point.point_won = None
                    point.point_end_type = None
                staged.append(point)
            winner = winners.get(game.keys)
            game_winners.append(None if winner is None else ("host" if winner == host else "guest"))
        won, lost = game_winners.count("host"), game_winners.count("guest")
        source = "known_winners"
        if span.entered is not None:
            won, lost, source = span.entered.host, span.entered.guest, "entered"
        tiebreak = games[-1].tiebreak
        sets.append(SetRecord(number, won, lost, tiebreak, staged))
        described.append(
            {
                "set_number": number,
                "games": len(games),
                "games_won": won,
                "games_lost": lost,
                "source": source,
                "complete": span.complete,
                "tiebreak": tiebreak,
                "game_winners": game_winners,
                "unknown_games": game_winners.count(None),
            }
        )
    return sets, {"sets": described, "entered_used": structure.entered_used}


def shot_patterns(
    points: Sequence, by_point: Mapping[int, list], confident: set[int]
) -> dict[str, float] | None:
    """Rally-length patterns, with win rates only over points whose winner is known.

    Args:
        points: The reconstructed points.
        by_point: Point number -> its shot rows.
        confident: Numbers of the points staged with a winner.

    Returns:
        `reconstruct.build_shot_pattern_summary`'s keys - the average
        rally length over every point, the two win rates over the
        points with a known winner only - plus how many those are
        (`points_with_known_winner`); None when there are no points.
    """
    summary = reconstruct.build_shot_pattern_summary(list(points), by_point)
    if summary is None:
        return None
    known = [point for point in points if point.point_number in confident]
    rates = reconstruct.build_shot_pattern_summary(known, by_point) or {}
    return {
        "avg_rally_length": summary["avg_rally_length"],
        "rally_win_rate_short": rates.get("rally_win_rate_short", 0.0),
        "rally_win_rate_long": rates.get("rally_win_rate_long", 0.0),
        "points_with_known_winner": float(len(known)),
    }


def score_notes(
    entered: Sequence[rules_stage.EnteredSet],
    score: Mapping,
    structure: rules_stage.Structure,
) -> list[str]:
    """Says what the staged score is made of - never a tally that hides unknowns.

    Args:
        entered: The entered score; empty when none was.
        score: `stage_sets`'s block.
        structure: What the rules made of the match.

    Returns:
        One or two sentences: how the entered score sits with the games
        found, and how many games' winners the tracker itself knows.
    """
    sets = score["sets"]
    games = sum(one["games"] for one in sets)
    unknown = sum(one["unknown_games"] for one in sets)
    known = (
        f"From the footage alone the tracker knows who won {games - unknown} of the {games} "
        f"game(s) it found and not the other {unknown}"
    )
    wanted = ", ".join(f"{one.host}-{one.guest}" for one in entered)
    if entered and structure.entered_used:
        return [
            f"The score shown ({wanted}) is the one you entered: it fits the games the tracker "
            "found, and was used to narrow which unseen point winners are possible, never to "
            f"change anything that was seen. {known}."
        ]
    shape = ", ".join(str(one["games"]) for one in sets) or "no"
    tally = ", ".join(f"{one['games_won']}-{one['games_lost']}" for one in sets) or "nothing"
    notes = [
        f"UNDETERMINED - the set score: the serving pattern gives {shape} game(s) per set "
        "(a set is only known to end at a tiebreak). The tally staged "
        f"({tally}) counts ONLY the games whose winner is known - it is not the score, and "
        f"games with an unknown winner are counted for nobody. {known}. What would resolve "
        "it: entering the final score, or choosing the unknown points' winners in review - "
        "the tally is counted again from the points when the match is finalized."
    ]
    if entered:
        notes.insert(
            0,
            f"UNDETERMINED - how the score you entered ({wanted}) fits: it does not match the "
            "games the tracker found, so it was not used and nothing seen was changed to make "
            "it fit. Why: a game was missed or added, or the score was entered wrongly. What "
            "would resolve it: the notes below name the games that do not add up.",
        )
    return notes


def discards_block(
    events: EventTrack, spans: Sequence[tuple[float, float]], config: PipelineConfig
) -> dict:
    """What the staged match says about kinks in the ball's path taken for nothing.

    So that "the ball was tracked there - why is there no hit?" can be
    answered from the staged file: a count per reason over the whole
    run, and each discarded kink that fell inside a point (within
    `discard_pad_seconds` of it), up to `max_staged_discards`.

    Args:
        events: The run's events.
        spans: (start, end) of every point.
        config: Supplies the padding and the limit.

    Returns:
        `{"total", "recorded", "by_reason", "in_points", "note"}`.
        `recorded` is how many reasons were kept; it is below `total`
        for checkpoints tracked before reasons were stored (then 0, and
        the note says so) or beyond `EventConfig.max_discards_kept`.
    """
    pad = config.discard_pad_seconds
    reasons: dict[str, int] = {}
    inside = []
    for discard in events.discards:
        reasons[discard.reason] = reasons.get(discard.reason, 0) + 1
        if any(start - pad <= discard.pts <= end + pad for start, end in spans):
            inside.append(discard.to_dict())
    note = None
    if events.discarded_kinks and not events.discards:
        note = (
            "Why each kink was discarded was not recorded in these checkpoints (they were "
            "tracked before reasons were kept): track again to have them."
        )
    return {
        "total": events.discarded_kinks,
        "recorded": len(events.discards),
        "by_reason": reasons,
        "in_points": inside[: config.max_staged_discards],
        "note": note,
    }


def _drift_notes(chunks: Sequence[ChunkResult], config: PipelineConfig) -> list[str]:
    """What the camera moving mid-match did, and what was done about it.

    A re-calibration refused for jumping too far is reported on its own
    (`_jump_note`), not as the camera creeping: which of the two
    placements is right there is not known.
    """
    jumped = [c for c in chunks if c.jump_px is not None]
    notes = [_jump_note(jumped, config)] if jumped else []
    moved = [
        c
        for c in chunks
        if c.jump_px is None and c.drift_px is not None and c.drift_px > config.drift_warn_px
    ]
    adopted = [c for c in chunks if c.recalibrated]
    judged = [c for c in chunks if c.alignment_px is not None and not c.recalibrated]
    refused = [c for c in judged if None not in c.alignment_px]
    unjudged = [c for c in judged if None in c.alignment_px]
    if not moved and not adopted:
        return notes
    shifts = [c.drift_px for c in moved + adopted]
    since = min(c.window.start for c in moved + adopted)
    text = (
        f"The court moved in the picture by up to {max(shifts):.0f}px from where "
        f"it was first calibrated (from about {since:.0f}s): the camera crept, was bumped or "
        "slipped."
    )
    if adopted:
        shown = "; ".join(
            f"{c.window.start:.0f}s ({c.alignment_px[0]:.2f}px -> {c.alignment_px[1]:.2f}px)"
            for c in adopted[:8]
        )
        more = f" and {len(adopted) - 8} more" if len(adopted) > 8 else ""
        text += (
            f" The tracker re-calibrated at {len(adopted)} chunk start(s) where a fresh "
            "calibration lay closer to the painted lines (mean distance from them, before -> "
            f"after: {shown}{more})."
        )
    if refused:
        text += (
            f" At {len(refused)} chunk start(s) a fresh calibration fitted no better and was not "
            "used."
        )
    if unjudged:
        text += (
            f" At {len(unjudged)} chunk start(s) a fresh calibration could not be checked "
            "against the footage, so it was not used."
        )
    if not adopted:
        if not config.recalibrate:
            why = "re-calibration is turned off"
        elif refused or unjudged:
            why = "no fresh calibration was shown to fit better"
        else:
            why = f"each move was within the {config.recalibrate_px:.0f}px re-calibration threshold"
        text += (
            f" The calibration was not replaced ({why}), so positions, bounces and line calls "
            "after that may be off by up to that much."
        )
    return notes + [text]


def _jump_note(jumped: Sequence[ChunkResult], config: PipelineConfig) -> str:
    """The UNDETERMINED note for re-calibrations refused as a different court."""
    shown = "; ".join(f"{c.window.start:.0f}s ({c.jump_px:.0f}px)" for c in jumped[:8])
    more = f" and {len(jumped) - 8} more" if len(jumped) > 8 else ""
    return (
        f"UNDETERMINED: at {len(jumped)} chunk start(s) a fresh calibration put the court far "
        f"from the one in use ({shown}{more}; the limit is {config.max_recalibrate_jump:.0%} of "
        "the picture's diagonal). That is not the camera creeping: either another court's "
        "lines were fitted there, or the camera was moved. The calibration in use was kept, "
        "so if the camera was moved, positions, bounces and line calls after that are on the "
        "old court placement. Look at the footage there; if the camera moved, track that "
        "stretch again from marked court keypoints."
    )


def _frame_gaps(
    index: PtsIndex, start: float, end: float, longer: float
) -> tuple[float, list[tuple[float, float]]]:
    """Dropped-frame gaps within a stretch that the ball track cannot bridge.

    A gap counts when it is longer than `longer` seconds and also longer
    than twice the recording's usual frame interval - so a low frame rate
    is never mistaken for dropped frames.

    Returns:
        (the threshold used, the gaps as (before, after) timestamps).
    """
    pts = np.asarray(index.pts)
    inside = pts[(pts >= start) & (pts <= end)]
    gaps = np.diff(inside)
    usual = float(np.median(np.diff(pts))) if len(pts) > 1 else 0.0
    threshold = max(longer, 2.0 * usual)
    where = np.flatnonzero(gaps > threshold)
    return threshold, [(float(inside[k]), float(inside[k + 1])) for k in where]


def _footage_notes(
    run: _Run, chunks: Sequence[ChunkResult], tracked: TrackedMatch, config: TrackerConfig
) -> list[str]:
    """What was wrong with the file itself, and what the pre-pass skipped."""
    notes = []
    info = run.source.info
    index = run.source.index
    first, last = float(index.pts[0]), float(index.pts[-1])
    if info.duration - (last - first) > config.video.truncation_seconds:
        notes.append(
            f"{run.video.name}'s header says it runs {info.duration:.0f}s but its frames stop at "
            f"{last - first:.0f}s: the file looks cut short (an interrupted recording or copy). "
            f"Only the {last - first:.0f}s that is there was tracked."
        )
    holes = [hole for chunk in chunks for hole in chunk.decode_holes]
    if holes:
        frames = sum(h[2] for h in holes)
        shown = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b, _ in holes[:6])
        more = f" and {len(holes) - 6} more" if len(holes) > 6 else ""
        notes.append(
            f"{frames} frame(s) in {len(holes)} stretch(es) could not be decoded ({shown}{more}): "
            "the file is damaged there. Nothing was tracked in them, so any shot inside one is "
            "missing rather than guessed."
        )
    longer, gaps = _frame_gaps(index, run.start, run.end, config.ball.max_gap_seconds)
    playing = [a for a in tracked.segmentation.attempts if a.kind != EXCLUDED]
    hit = sorted(
        {a.number for a in playing for g0, g1 in gaps if g0 < a.end + 0.5 and g1 > a.start - 0.5}
    )
    if hit:
        worst = max(g1 - g0 for g0, g1 in gaps)
        shown = ", ".join(str(n) for n in hit[:15]) + (" and more" if len(hit) > 15 else "")
        notes.append(
            f"The recording drops frames: {len(gaps)} gap(s) longer than {longer:.2f}s (the "
            f"longest {worst:.2f}s) - longer than the ball track bridges - and some fall inside "
            f"the play of {len(hit)} point(s) (point numbers {shown}). A hit or bounce during "
            "one can be missed; real frame timestamps were used, so times and speeds allow for "
            "the gaps."
        )
    elif gaps and not playing:
        # No point to place them in is not "none fell inside a point": the
        # bench's dropped-frame clip lost its only point and said just that.
        worst = max(g1 - g0 for g0, g1 in gaps)
        notes.append(
            f"The recording drops frames: {len(gaps)} gap(s) longer than {longer:.2f}s (the "
            f"longest {worst:.2f}s) - longer than the ball track bridges. No point was found to "
            "place them in, so a missed serve or hit may have fallen in one."
        )
    elif info.is_vfr:
        notes.append(
            f"{run.video.name} drops frames now and then; real frame timestamps were used "
            "throughout, so times and speeds allow for it, and no gap long enough to break the "
            "ball track fell inside a point."
        )
    if run.dead_time is not None:
        notes.append(run.dead_time.note())
    return notes


def _write_progress(path: Path, progress: TrackingProgress) -> None:
    """Writes the latest progress where another process can read it."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, json.dumps(asdict(progress)).encode("utf-8"))
    except OSError as error:  # progress is a courtesy; never stop a run for it
        logger.warning("Could not write progress to %s: %s", path, error)


def _hand_over(tracker: PlayerTracker) -> tuple:
    """Takes a tracker's observations, state, swaps and judgements at a chunk's edge."""
    return tracker.take_observations(), tracker.snapshot(), tracker.swaps, tracker.candidates


def _rate(elapsed: float, tracked_video: float) -> float | None:
    """Wall-clock seconds per minute of video, once something was tracked."""
    return None if tracked_video <= 0 else elapsed / tracked_video * 60.0


def chunk_span(start: float, end: float) -> str:
    """A chunk's span for the progress message, in whole seconds.

    A video's first frame can sit a little before 0 s (-0.30 s on the
    rehearsal clip), which printed as "-0-150s"; times are clamped at 0.

    Args:
        start: The chunk's start, in video seconds.
        end: Its end.

    Returns:
        For example "0-150s".
    """
    return f"{max(0.0, start):.0f}-{max(0.0, end):.0f}s"


def _eta(elapsed: float, tracked_video: float, remaining_video: float) -> float | None:
    """Estimated seconds left, from this run's own speed."""
    return None if tracked_video <= 0 else elapsed / tracked_video * remaining_video
