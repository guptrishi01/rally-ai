"""The practice front door: one wall-practice video in, one staged session out.

`PracticePipeline.run` reuses the match tracker's readers and detectors
and none of its match logic:

========================  ==================================================
Stage                     At a wall
========================  ==================================================
video / PTS index         `video.load_video`, unchanged (no checksum: the
                          output is keyed on the file's name and range).
calibration               Optional (`ground.find_ground`): floor marks,
                          then court keypoints, then automatic court
                          calibration; otherwise image space only.
player                    One person (`player.PlayerFollower`) from the
                          same person detector; everyone else ignored.
ball                      `ball.MotionBallDetector` and
                          `ball.link_candidates`, **without** a
                          calibration: a wall session's ball leaves any
                          court volume, so the image-space limits apply.
events                    `practice.events`: hits, wall rebounds, ground
                          bounces, rallies - the onset reader
                          (`events.read_audio_onsets`) confirms them.
strokes                   Any `strokes.StrokeClassifier`;
                          `PracticeStrokeClassifier` by default, with the
                          pinned pose model when available.
segment / rules / scoring Not used: no serves, points, games or score.
========================  ==================================================

Everything runs on frames scaled to `PracticeConfig.process_width`, so all
pixel positions in the staged file are in that processed frame (its size
is recorded). A finished session is skipped when run again, unless
`force` - the repo's "an existing output means skip" rule. A practice
video is minutes long, not hours, so there are no chunk checkpoints: an
interrupted run starts again.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path

import numpy as np

from swingvision_import import review

from .. import calibrate, models
from .. import events as events_stage
from .. import players as players_stage
from .. import strokes as strokes_stage
from .. import video as video_stage
from ..ball import BallDetector, BallTrack, CandidateStream, MotionBallDetector, link_candidates
from ..calibrate import CalibrationResult
from ..config import EventConfig, TrackerConfig
from ..events import AudioOnsets, HitEvent
from ..players import NEAR, PersonDetector
from ..provenance import Tagged, weakest
from ..strokes import HitContext, PoseEstimator, StrokeClassifier
from ..video import PtsIndex, VideoFrame, VideoSource
from . import ground as ground_stage
from . import strokes as practice_strokes
from .config import PracticeConfig
from .events import SessionEvents, detect_practice_events
from .player import PlayerFollower, PlayerTrack
from .session import build_session, default_output_dir, tracks_dict, write_session

logger = logging.getLogger(__name__)

SUFFIX = ".practice.json"


class PracticeError(Exception):
    """A practice run could not go on; the message says what to do."""


@dataclass
class PracticeStages:
    """Every model and reader the practice pipeline uses, each injectable.

    Anything left None is built when a run starts: the pinned YOLO person
    and pose models (falling back, with a note, to the motion detector and
    to no pose), the classic motion ball detector, the practice stroke
    classifier, and the real video, audio and calibration readers. Tests
    pass fakes; none needs torch or a model file.

    Attributes:
        person_detector: Finds people in a frame.
        pose_estimator: Finds the player's keypoints; None to load the
            pinned model (when `use_pose`).
        use_pose: False to name strokes from the ball alone.
        ball_detector: frame rate -> a fresh ball detector.
        stroke_classifier: Names each hit's stroke.
        audio_reader: (video, start, end) -> onsets, or None without audio.
        frame_reader: (video, start, end, index, width) -> frames in order.
        video_loader: video -> `VideoSource`.
        calibrator: (video, at) -> an automatic court `CalibrationResult`.
        try_automatic_calibration: False to skip automatic court
            calibration (it costs a few seconds and usually abstains at a
            wall).
    """

    person_detector: PersonDetector | None = None
    pose_estimator: PoseEstimator | None = None
    use_pose: bool = True
    ball_detector: Callable[[float | None], BallDetector] | None = None
    stroke_classifier: StrokeClassifier | None = None
    audio_reader: Callable[[Path, float, float], AudioOnsets | None] | None = None
    frame_reader: (
        Callable[[Path, float, float, PtsIndex | None, int | None], Iterable[VideoFrame]] | None
    ) = None
    video_loader: Callable[[Path], VideoSource] | None = None
    calibrator: Callable[[Path, float], CalibrationResult] | None = None
    try_automatic_calibration: bool = True


@dataclass
class PracticeProgress:
    """How far a run has got.

    Attributes:
        stage: "skipped", "opening", "calibrating", "tracking", "reading",
            "strokes" or "staged".
        fraction: Share of the video tracked, 0 to 1.
        message: A sentence for a person.
    """

    stage: str
    fraction: float = 0.0
    message: str = ""


def _flight_seen(ball: BallTrack, low: float, high: float, share: float) -> bool:
    """Whether the ball was followed for at least `share` of the frames in (low, high)."""
    frames = ball.frame_pts[(ball.frame_pts > low) & (ball.frame_pts < high)]
    if not len(frames):
        return False
    seen = sum(1 for o in ball.observations if low < o.pts < high)
    return seen / len(frames) >= share


def bounce_context(
    events: SessionEvents, ball: BallTrack, config: PracticeConfig
) -> tuple[dict[int, bool], dict[int, bool], dict[int, float], dict[int, str]]:
    """For each hit: bounce seen, ball followed, time since the rebound, status.

    The stretch looked at is from the wall rebound before the hit (when
    one was seen since the previous hit) to the hit.

    Args:
        events: The session's events.
        ball: The ball's track.
        config: Supplies `volley_flight_coverage` and `max_hit_gap`.

    Returns:
        (bounced, followed, seconds since the rebound, status) per hit
        index; status is "seen", "not seen (followed)" or "unknown".
    """
    bounced, followed, quiet, status = {}, {}, {}, {}
    for index, hit in enumerate(events.hits):
        previous = events.hits[index - 1].pts if index else hit.pts - config.max_hit_gap
        walls = [w.pts for w in events.walls if previous < w.pts < hit.pts]
        start = walls[-1] if walls else None
        quiet[index] = float("inf") if start is None else hit.pts - start
        low = start if start is not None else previous
        bounced[index] = any(low < b.pts < hit.pts for b in events.bounces)
        followed[index] = start is not None and _flight_seen(
            ball, start, hit.pts, config.volley_flight_coverage
        )
        status[index] = (
            "seen" if bounced[index] else "not seen (followed)" if followed[index] else "unknown"
        )
    return bounced, followed, quiet, status


def hit_event(hit) -> HitEvent:
    """Turns a practice hit into the `events.HitEvent` a classifier reads.

    Args:
        hit: A `PracticeEvent` of kind hit.

    Returns:
        The hit as the near-end player's, with no court position.
    """
    return HitEvent(
        pts=hit.pts,
        time_uncertainty=hit.time_uncertainty,
        side=NEAR,
        player="A",
        zone=None,
        position=None,
        position_provenance=None,
        foot_clipped=False,
        image_xy=hit.image_xy,
        confidence=hit.confidence,
        provenance=hit.provenance,
        cues=hit.cues,
        audio_strength=hit.audio_strength,
        reason=hit.reason,
    )


def place_on_floor(
    events: SessionEvents,
    player: PlayerTrack,
    plane,
    size: tuple[int, int],
    config: PracticeConfig,
) -> tuple[dict[int, dict], dict[int, dict], int]:
    """Places each hit's feet and each bounce on the calibrated floor.

    Args:
        events: The session's events.
        player: The player's track.
        plane: The `ground.GroundPlane`, or None when uncalibrated.
        size: The processed frame's (width, height).
        config: Supplies the frame-edge margin.

    Returns:
        (hit index -> tagged feet position, bounce index -> tagged
        position, how many hits had the feet cut off by the frame). Empty
        without a plane; a hit with no player box near it has no entry.
    """
    positions, bounces, clipped = {}, {}, 0
    if plane is None:
        return positions, bounces, clipped
    for index, hit in enumerate(events.hits):
        sighting = player.nearest(hit.pts, 0.3)
        if sighting is None:
            continue
        if sighting.box[3] >= size[1] * (1 - config.players.foot_edge_margin):
            clipped += 1
            continue
        spot = plane.place(sighting.feet)
        if spot is not None:
            positions[index] = Tagged(
                spot,
                weakest([plane.provenance, sighting.provenance]),
                round(sighting.confidence, 3),
                f"{plane.mode}+{player.source}",
            ).to_dict()
    for index, bounce in enumerate(events.bounces):
        spot = None if bounce.image_xy is None else plane.place(bounce.image_xy)
        if spot is not None:
            bounces[index] = Tagged(
                spot,
                weakest([plane.provenance, bounce.provenance]),
                round(bounce.confidence, 3),
                plane.mode,
            ).to_dict()
    return positions, bounces, clipped


class PracticePipeline:
    """Tracks a wall-practice video and stages the session.

    Attributes:
        config: Practice settings.
        stages: Injected models and readers.
    """

    def __init__(
        self, config: PracticeConfig | None = None, stages: PracticeStages | None = None
    ) -> None:
        """Initializes the pipeline.

        Args:
            config: Practice settings.
            stages: Injected models and readers; built when omitted.
        """
        self.config = config or PracticeConfig()
        self.stages = stages or PracticeStages()

    # ------------------------------------------------------------------
    # Readers
    # ------------------------------------------------------------------

    def _load(self, video: Path) -> VideoSource:
        """Opens the recording."""
        if self.stages.video_loader is not None:
            return self.stages.video_loader(video)
        return video_stage.load_video(video, self.config.video, checksum=False)

    def _frames(
        self, video: Path, start: float, end: float, index: PtsIndex | None, width: int | None
    ) -> Iterable[VideoFrame]:
        """Decodes a stretch at the processing width."""
        if self.stages.frame_reader is not None:
            return self.stages.frame_reader(video, start, end, index, width)
        return video_stage.iter_frames(
            video, start=start, end=end, width=width, index=index, config=self.config.video
        )

    def _audio(self, video: Path, start: float, end: float) -> AudioOnsets | None:
        """Reads the stretch's sharp sounds."""
        if self.stages.audio_reader is not None:
            return self.stages.audio_reader(video, start, end)
        settings = replace(EventConfig(), audio_min_strength=self.config.audio_min_strength)
        return events_stage.read_audio_onsets(video, start, end, settings)

    def _automatic(self, video: Path, at: float) -> CalibrationResult:
        """Automatic court calibration at one moment."""
        if self.stages.calibrator is not None:
            return self.stages.calibrator(video, at)
        return calibrate.calibrate_video(video, at, TrackerConfig(video=self.config.video))

    def _person(self) -> tuple[PersonDetector, str | None]:
        """The person detector, and a note when it fell back."""
        if self.stages.person_detector is not None:
            return self.stages.person_detector, None
        config = self.config
        try:
            loaded = models.load_person_model(config.models)
            return (
                players_stage.YoloPersonDetector(
                    loaded.model, config.players, config.models, loaded.source
                ),
                None,
            )
        except Exception as error:  # noqa: BLE001 - any failure falls back, with a note
            logger.warning("Person model unavailable (%s); using the motion detector.", error)
            return players_stage.MotionPersonDetector(None, config.players), (
                f"No learned person detector could be loaded ({error}); the player was followed "
                "by the motion detector, which loses a player who stands still."
            )

    def _pose(self) -> tuple[PoseEstimator | None, str | None]:
        """The pose estimator (or None), and a note when it could not be had."""
        if self.stages.pose_estimator is not None or not self.stages.use_pose:
            return self.stages.pose_estimator, None
        config = self.config
        try:
            loaded = models.load_pose_model(config.models)
            return (
                strokes_stage.YoloPoseEstimator(
                    loaded.model, config.strokes, config.models, loaded.source
                ),
                None,
            )
        except Exception as error:  # noqa: BLE001 - any failure falls back, with a note
            logger.warning("Pose model unavailable (%s); strokes from the ball alone.", error)
            return None, f"No pose model could be loaded ({error}); strokes from the ball alone."

    def staged_path(self, video: Path, start: float, end: float, output_dir: Path | None) -> Path:
        """Where a session is (or will be) staged.

        Args:
            video: The recording.
            start: The range's first second.
            end: Its last second.
            output_dir: The folder; the configured or default one if None.

        Returns:
            `<folder>/<video name>_<start>-<end>.practice.json`.
        """
        folder = output_dir or self.config.output_dir or default_output_dir()
        name = review.slugify_filename(Path(video).stem)[:60]
        return Path(folder) / f"{name}_{start:.1f}-{end:.1f}{SUFFIX}"

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------

    def run(
        self,
        video: Path | str,
        *,
        start: float | None = None,
        end: float | None = None,
        floor_marks: tuple | None = None,
        keypoints=None,
        output_dir: Path | None = None,
        force: bool = False,
        progress: Callable[[PracticeProgress], None] | None = None,
    ) -> Path:
        """Tracks a practice video and stages the session.

        Args:
            video: The recording.
            start: First second to track; the recording's start if omitted.
            end: Last second; its end if omitted.
            floor_marks: (marks, size clicked on) from
                `ground.load_floor_marks`, if the floor was marked.
            keypoints: `pipeline.ManualKeypoints`, if court keypoints were
                clicked.
            output_dir: Where to stage; the configured or default folder
                if None.
            force: Track again even when the session is already staged.
            progress: Called as the run advances.

        Returns:
            The staged session's path (the existing one, untouched, when
            already staged and `force` is not given).

        Raises:
            ValueError: If the range is empty.
            PracticeError: If no frame could be decoded in the range.
            tracking.video.VideoError: If the video cannot be read.
        """
        config, stages = self.config, self.stages
        tell = progress or (lambda _update: None)
        video = Path(video).resolve()
        tell(PracticeProgress("opening", message=f"Reading {video.name}'s frame timestamps."))
        source = self._load(video)
        first, last = float(source.index.pts[0]), float(source.index.pts[-1])
        run_start = first if start is None else max(first, float(start))
        run_end = last if end is None else min(last, float(end))
        if not run_end > run_start:
            raise ValueError(
                f"Nothing to track between {run_start:.2f}s and {run_end:.2f}s: the recording "
                f"runs from {first:.2f}s to {last:.2f}s."
            )
        staged = self.staged_path(video, run_start, run_end, output_dir)
        if staged.exists() and not force:
            tell(PracticeProgress("skipped", 1.0, f"Already staged at {staged}; pass force."))
            return staged
        info = source.info
        width = config.process_width
        if width is None or width >= info.width:
            width = None
        scale = 1.0 if width is None else width / info.width

        tell(PracticeProgress("calibrating", message="Looking for a floor calibration."))
        keypoint_fit = None
        if keypoints is not None:
            size = (info.width, info.height)
            keypoint_fit = lambda: calibrate.calibrate_from_points(  # noqa: E731
                keypoints.points, size, TrackerConfig().calibration, keypoints.template_kind
            )
        automatic = None
        if stages.try_automatic_calibration:
            automatic = lambda: self._automatic(video, run_start + 1.0)  # noqa: E731
        found = ground_stage.find_ground(
            (info.width, info.height),
            scale,
            floor_marks,
            keypoint_fit,
            automatic,
            config.min_floor_marks,
            config.max_floor_residual_m,
        )
        notes = list(found.attempts)
        person, person_note = self._person()
        pose, pose_note = self._pose()
        notes += [note for note in (person_note, pose_note) if note]
        factory = stages.ball_detector or (
            lambda fps: MotionBallDetector(None, config.ball, fps)
        )
        detector = factory(info.nominal_fps)
        classifier = stages.stroke_classifier or practice_strokes.PracticeStrokeClassifier(
            config.strokes
        )

        tracked = self._track(video, source, run_start, run_end, width, person, detector, tell)
        player, ball, size, frames = tracked
        tell(PracticeProgress("reading", 1.0, "Reading hits, rebounds and rallies."))
        audio = self._audio(video, run_start, run_end)
        events = detect_practice_events(ball, player, audio, config, run_end)

        tell(PracticeProgress("strokes", 1.0, "Naming strokes."))
        poses = {}
        if pose is not None and events.hits:
            poses = self._poses(video, source, events, player, pose, width, run_start, run_end)
        bounced, followed, quiet, status = bounce_context(events, ball, config)
        strokes = {}
        for index, hit in enumerate(events.hits):
            sighting = player.nearest(hit.pts, 0.3)
            context = HitContext(
                index=index,
                hit=hit_event(hit),
                rival_quiet_before=quiet[index],
                watched_before=hit.pts - run_start,
                bounced_before=bounced[index],
                box=None if sighting is None else sighting.box,
                poses=tuple(poses.get(index, ())),
                handedness=config.handedness,
            )
            strokes[index] = practice_strokes.classify_hit(classifier, context, followed[index])

        positions, bounce_positions, clipped = place_on_floor(
            events, player, found.plane, size, config
        )
        if clipped:
            notes.append(
                f"{clipped} hit(s) have no position: your feet were cut off by the bottom "
                "of the frame. Aim the camera so your whole body stays in view."
            )
        quality = player.quality()
        if quality["detector_frames"] and quality["found"] < 0.5:
            notes.append(
                f"You were found in only {quality['found']:.0%} of the frames looked at; hits "
                "away from where you were found cannot be told from wall rebounds."
            )
        notes.append(
            "The practice thresholds are first guesses, checked only on synthetic paths; the "
            "ground-truth evaluator (scripts/eval_practice.py) is how they get measured."
        )
        session = build_session(
            video={
                "path": str(video),
                "name": video.name,
                "width": info.width,
                "height": info.height,
                "nominal_fps": info.nominal_fps,
                "duration": info.duration,
                "variable_frame_rate": info.is_vfr,
                "range": [round(run_start, 3), round(run_end, 3)],
                "processed_size": list(size),
                "frames_processed": frames,
                "clock": "the video's own presentation timestamps, seconds",
            },
            events=events,
            strokes=strokes,
            bounce_status=status,
            positions=positions,
            ground=found.to_dict(),
            ball_quality=self._ball_quality(ball, events),
            player_quality=quality,
            audio={
                "read": audio is not None,
                "onsets": 0 if audio is None else int(len(audio.times)),
                "onset_times": [] if audio is None else [round(float(t), 3) for t in audio.times],
                "min_strength": config.audio_min_strength,
            },
            models_used={
                "person": person.name,
                "pose": None if pose is None else pose.name,
                "ball": detector.name,
                "stroke_classifier": classifier.name,
                "handedness": config.handedness,
            },
            notes=notes,
            max_hit_gap=config.max_hit_gap,
            unclassified_kept=config.unclassified_kept,
            bounce_positions=bounce_positions,
            tracks=tracks_dict(player, ball, size),
        )
        write_session(staged, session)
        tell(PracticeProgress("staged", 1.0, f"Staged {staged}."))
        return staged

    def _track(
        self,
        video: Path,
        source: VideoSource,
        start: float,
        end: float,
        width: int | None,
        person: PersonDetector,
        detector: BallDetector,
        tell: Callable[[PracticeProgress], None],
    ) -> tuple[PlayerTrack, BallTrack, tuple[int, int], int]:
        """One pass over the frames: ball candidates every frame, people every n-th.

        Returns:
            (the player's track, the ball's track, processed frame size,
            frames processed).

        Raises:
            PracticeError: If no frame was decoded.
        """
        config = self.config
        follower = PlayerFollower(
            person.name,
            min_confidence=config.players.min_confidence,
            match_iou=config.players.match_iou,
            match_pad=config.players.match_pad,
            lost_seconds=config.lost_seconds,
            max_interpolation_seconds=config.players.max_interpolation_seconds,
        )
        stream = CandidateStream(detector)
        found = []
        size = None
        count = 0
        began = time.perf_counter()
        for frame in self._frames(video, start, end, source.index, width):
            if size is None:
                size = (int(frame.image.shape[1]), int(frame.image.shape[0]))
            if count % config.person_stride == 0:
                follower.update(frame.pts, person.detect(frame.image))
            found.extend(stream.push(frame))
            count += 1
            if count % 600 == 0:
                share = (frame.pts - start) / (end - start)
                spent = time.perf_counter() - began
                tell(
                    PracticeProgress(
                        "tracking",
                        min(1.0, share),
                        f"{frame.pts - start:.0f}s of {end - start:.0f}s tracked "
                        f"({spent:.0f}s so far).",
                    )
                )
        found.extend(stream.finish())
        if size is None:
            raise PracticeError(
                f"No frame could be decoded between {start:.1f}s and {end:.1f}s of {video.name}."
            )
        player = follower.finish()
        ball = link_candidates(found, size, None, player, config.ball, source=detector.name)
        return player, ball, size, count

    def _poses(
        self,
        video: Path,
        source: VideoSource,
        events: SessionEvents,
        player: PlayerTrack,
        estimator: PoseEstimator,
        width: int | None,
        start: float,
        end: float,
    ) -> dict:
        """Poses around every hit, decoding only near them."""
        strokes = self.config.strokes
        spans: list[list[float]] = []
        for hit in events.hits:
            low = max(start, hit.pts - strokes.window_before - 0.05)
            high = min(end, hit.pts + strokes.window_after + 0.05)
            if spans and low <= spans[-1][1] + 1.0:
                spans[-1][1] = max(spans[-1][1], high)
            else:
                spans.append([low, high])
        frames = chain.from_iterable(
            self._frames(video, low, high, source.index, width) for low, high in spans
        )
        return practice_strokes.estimate_poses(
            frames,
            [(index, hit.pts) for index, hit in enumerate(events.hits)],
            player,
            estimator,
            strokes,
        )

    @staticmethod
    def _ball_quality(ball: BallTrack, events: SessionEvents) -> dict:
        """The ball track's quality over the whole range and over the rallies."""
        overall = ball.quality().to_dict()
        frames = seen = 0
        for rally in events.rallies:
            part = ball.quality(rally.start - 0.5, rally.end + 0.5)
            frames += part.frames
            seen += part.measured + part.bridged
        overall["rally_frames"] = frames
        overall["rally_coverage"] = round(seen / frames, 3) if frames else None
        overall["coverage"] = round(float(overall["coverage"]), 3)
        overall["mean_confidence"] = round(float(overall["mean_confidence"]), 3)
        return {key: (float(v) if isinstance(v, np.floating) else v) for key, v in overall.items()}
