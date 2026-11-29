"""Naming wall-practice strokes through the tracker's `StrokeClassifier` seam.

Every hit is handed to a classifier as a `strokes.HitContext`, the same
object the match tracker builds, so any `StrokeClassifier` - the rules
here, or a learned one plugged in later - can be used. What the fields
mean at a wall:

* `hit.side` is always "near": the player has their back to the camera,
  so their right is the picture's right (the match tracker's near-end
  mirror convention).
* `hit.position` is always **None**. The match rules key serves and
  volleys on where the hitter stands on a court (behind the baseline,
  inside the service line); at a wall those places do not exist, so no
  court position is offered for a classifier to misread. The player's
  position in metres, when the floor is calibrated, is reported
  separately in the staged session.
* `rival_quiet_before` is the time since the wall's rebound - the wall
  plays the part of the other player - or infinite when none was seen.
* `bounced_before` is whether a ground bounce was seen since that rebound.

`PracticeStrokeClassifier` (the default) names a stroke from which side of
the body contact was on - by the ball's position against the player's box
at contact and by the hitting wrist in the pose, combined as
`strokes.RuleStrokeClassifier` combines them - and from whether the ball
bounced:

* bounce seen -> a groundstroke (`measured`);
* no bounce seen **and** the ball followed for at least
  `volley_flight_coverage` of the way from the wall -> a volley
  (`inferred`: an unseen bounce and no bounce look alike otherwise);
* otherwise the stroke is left **unknown**, but its side is still
  reported (`PracticeStroke.side`), so forehand and backhand counts do not
  depend on seeing the bounce.

A match classifier such as `RuleStrokeClassifier` given these contexts will
mostly answer unknown (it needs a court position); it is accepted all the
same, and its forehand/backhand names give the side.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..config import StrokeConfig
from ..provenance import Provenance, Tagged
from ..strokes import (
    BACKHAND,
    BACKHAND_VOLLEY,
    FOREHAND,
    FOREHAND_VOLLEY,
    OVERHEAD,
    UNKNOWN,
    HitContext,
    PoseEstimator,
    PoseSample,
    StrokeClassifier,
    StrokeLabel,
)
from ..video import VideoFrame
from .player import PlayerTrack

logger = logging.getLogger(__name__)

SOURCE = "practice-stroke-rules-v1"
FOREHAND_SIDE = "forehand"
BACKHAND_SIDE = "backhand"

# COCO keypoint order, as the pose model reports it.
_NOSE, _LEFT_SHOULDER, _RIGHT_SHOULDER = 0, 5, 6
_LEFT_WRIST, _RIGHT_WRIST, _LEFT_HIP, _RIGHT_HIP = 9, 10, 11, 12


@dataclass(frozen=True)
class PracticeStroke:
    """A hit's stroke, and the side of the body it was struck on.

    Attributes:
        label: The classifier's label (stroke "unknown" when it abstained).
        side: "forehand" or "backhand", tagged; None when not told. Known
            more often than the stroke: a hit whose bounce was not settled
            still has a side.
    """

    label: StrokeLabel
    side: Tagged[str] | None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The label's fields plus the side.
        """
        out = self.label.to_dict()
        out["side"] = None if self.side is None else self.side.to_dict()
        return out


def side_of_stroke(label: StrokeLabel) -> Tagged[str] | None:
    """The side a stroke's name implies, for classifiers that give no side.

    Args:
        label: Any classifier's label.

    Returns:
        "forehand"/"backhand" tagged like the stroke, or None.
    """
    name = label.stroke.value
    if name in (FOREHAND, FOREHAND_VOLLEY):
        side = FOREHAND_SIDE
    elif name in (BACKHAND, BACKHAND_VOLLEY):
        side = BACKHAND_SIDE
    else:
        return None
    return Tagged(side, label.stroke.provenance, label.stroke.confidence, label.stroke.source)


class PracticeStrokeClassifier:
    """Names wall-practice strokes from contact side and the bounce.

    A `strokes.StrokeClassifier`: `classify` takes a `HitContext`. The
    practice pipeline calls `classify_practice`, which also takes whether
    the ball was followed from the wall to the hit.

    Attributes:
        name: "practice-stroke-rules-v1".
    """

    name = SOURCE

    def __init__(self, config: StrokeConfig | None = None) -> None:
        """Initializes the classifier.

        Args:
            config: Margins and the confidence floor; see `StrokeConfig`.
        """
        self._config = config or StrokeConfig()

    def _from_ball(self, context: HitContext) -> tuple[bool | None, int | None]:
        """Overhead / side from where the ball was against the box at contact."""
        hit, box = context.hit, context.box
        if box is None or hit.image_xy is None or hit.provenance is Provenance.INFERRED:
            return None, None
        tall = box[3] - box[1]
        overhead = None
        if hit.image_xy[1] <= box[1] + 0.05 * tall:
            overhead = True
        elif hit.image_xy[1] >= box[1] + self._config.overhead_margin * tall:
            overhead = False
        offset = (hit.image_xy[0] - (box[0] + box[2]) / 2) / tall
        side = None if abs(offset) < self._config.side_margin else int(np.sign(offset))
        return overhead, side

    def _from_pose(self, context: HitContext) -> tuple[bool | None, int | None]:
        """Overhead / side from the hitting wrist against head and shoulders."""
        config = self._config
        floor = config.min_keypoint_confidence
        wrist_index = _RIGHT_WRIST if context.handedness == "right" else _LEFT_WRIST
        if context.box is None:
            return None, None
        tall = context.box[3] - context.box[1]
        overhead = None
        offsets = []
        for sample in context.poses:
            pose = sample.pose
            wrist = pose.point(wrist_index, floor)
            left, right = pose.point(_LEFT_SHOULDER, floor), pose.point(_RIGHT_SHOULDER, floor)
            if wrist is None or left is None or right is None:
                continue
            shoulders = (left + right) / 2
            hips = [pose.point(index, floor) for index in (_LEFT_HIP, _RIGHT_HIP)]
            torso = 0.3 * tall
            if hips[0] is not None and hips[1] is not None:
                torso = float(np.hypot(*((hips[0] + hips[1]) / 2 - shoulders)))
            nose = pose.point(_NOSE, floor)
            head = nose[1] if nose is not None else shoulders[1] - 0.5 * torso
            overhead = bool(overhead or wrist[1] < head - config.overhead_margin * torso)
            if sample.pts <= context.hit.pts + 0.02:
                offsets.append((wrist[0] - shoulders[0]) / tall)
        side = None
        if offsets and abs(float(np.median(offsets))) >= config.side_margin:
            side = int(np.sign(np.median(offsets)))
        return overhead, side

    def _contact(self, context: HitContext) -> tuple:
        """(overhead, overhead_by, side, side_by, confidence, pose_used)."""
        ball_over, ball_side = self._from_ball(context)
        pose_over, pose_side = self._from_pose(context)
        overhead, by = (ball_over, "ball") if ball_over is not None else (pose_over, "pose")
        if ball_side is not None and pose_side is None:
            side, side_by, sure = ball_side, "ball", 0.65
        elif ball_side is not None and pose_side == ball_side:
            side, side_by, sure = ball_side, "ball and pose", 0.8
        elif ball_side is not None:
            side, side_by, sure = ball_side, "ball; the pose disagreed", 0.5
        elif pose_side is not None:
            side, side_by, sure = pose_side, "pose alone", 0.55
        else:
            side, side_by, sure = None, "", 0.0
        used = pose_over is not None or pose_side is not None
        return overhead, by, side, side_by, sure, used

    def classify(self, context: HitContext) -> StrokeLabel:
        """Names one hit's stroke (the `StrokeClassifier` protocol).

        Args:
            context: The hit and what is known around it.

        Returns:
            The label; a hit with no bounce seen comes out unknown here,
            since the protocol carries no word on how closely the ball was
            followed.
        """
        return self.classify_practice(context, flight_seen=False).label

    def classify_practice(self, context: HitContext, flight_seen: bool) -> PracticeStroke:
        """Names one hit's stroke and side.

        Args:
            context: The hit and what is known around it.
            flight_seen: Whether the ball was followed for at least
                `volley_flight_coverage` of the way from the wall's rebound
                to this hit - so that "no bounce seen" means no bounce.

        Returns:
            The stroke and side.
        """
        config = self._config
        overhead, by, side, side_by, sure, used = self._contact(context)

        def done(stroke: str, confidence: float, origin: Provenance, reason: str, hand=None):
            """Builds the result, falling back to unknown when unsure."""
            if stroke != UNKNOWN and confidence < config.min_confidence:
                reason = f"{reason}; too unsure ({confidence:.2f}) to name it {stroke}"
                stroke = UNKNOWN
            label = StrokeLabel(
                index=context.index,
                stroke=Tagged(stroke, origin, None if stroke == UNKNOWN else confidence, self.name),
                spin=None,
                reason=reason,
                pose_used=used,
            )
            told = None
            if hand is not None and sure >= config.min_confidence:
                told = Tagged(hand, Provenance.MEASURED, sure, self.name)
            return PracticeStroke(label, told)

        if overhead:
            return done(
                OVERHEAD,
                0.7 if by == "ball" else 0.55,
                Provenance.MEASURED,
                f"struck overhead (by the {by})",
            )
        if side is None:
            return done(UNKNOWN, 0.0, Provenance.INFERRED, "the side of contact was not seen")
        own_right = side > 0
        forehand = own_right == (context.handedness == "right")
        hand = FOREHAND_SIDE if forehand else BACKHAND_SIDE
        where = (
            f"contact on the player's {'right' if own_right else 'left'} (by the {side_by}), "
            f"taken as {context.handedness}-handed"
        )
        if context.bounced_before:
            return done(
                FOREHAND if forehand else BACKHAND,
                sure,
                Provenance.MEASURED,
                f"{where}; a ground bounce was seen before it",
                hand,
            )
        if flight_seen:
            return done(
                FOREHAND_VOLLEY if forehand else BACKHAND_VOLLEY,
                sure * 0.8,
                Provenance.INFERRED,
                f"{where}; the ball was followed from the wall with no bounce seen",
                hand,
            )
        return done(
            UNKNOWN,
            0.0,
            Provenance.INFERRED,
            f"{where}; no bounce was seen, but the ball was not followed closely enough from "
            "the wall to rule one out, so groundstroke or volley is not said",
            hand,
        )


def classify_hit(
    classifier: StrokeClassifier, context: HitContext, flight_seen: bool
) -> PracticeStroke:
    """Runs any classifier on one practice hit.

    Args:
        classifier: A `PracticeStrokeClassifier` or any other
            `StrokeClassifier`.
        context: The hit.
        flight_seen: See `PracticeStrokeClassifier.classify_practice`.

    Returns:
        The stroke and side; for a classifier with no notion of side, the
        side its stroke name implies.
    """
    if isinstance(classifier, PracticeStrokeClassifier):
        return classifier.classify_practice(context, flight_seen)
    label = classifier.classify(context)
    return PracticeStroke(label, side_of_stroke(label))


def estimate_poses(
    frames: Iterable[VideoFrame],
    hits: Sequence[tuple[int, float]],
    player: PlayerTrack,
    estimator: PoseEstimator,
    config: StrokeConfig | None = None,
) -> dict[int, tuple[PoseSample, ...]]:
    """Runs the pose estimator on a few frames around each hit.

    Args:
        frames: Frames in order covering the hits' windows (other frames
            are skipped).
        hits: (index, time) of each hit to pose.
        player: The player's track, for their box.
        estimator: Finds keypoints in a box.
        config: Window, frames per hit and the size floor.

    Returns:
        Hit index to its poses, in time order; hits with none are absent.
    """
    config = config or StrokeConfig()
    before, after = config.window_before, config.window_after
    wanted = {
        index: list(np.linspace(pts - before, pts + after, config.pose_frames))
        for index, pts in hits
    }
    times = dict(hits)
    found: dict[int, list[PoseSample]] = {}
    for frame in frames:
        for index, targets in wanted.items():
            if not targets or frame.pts < targets[0] - 1e-6 or frame.pts > times[index] + after:
                continue
            while targets and targets[0] <= frame.pts + 1e-6:
                targets.pop(0)
            sighting = player.at(frame.pts)
            if sighting is None or sighting.height < config.min_player_height * (
                frame.image.shape[0]
            ):
                continue
            pose = estimator.estimate(frame.image, sighting.box)
            if pose is not None:
                found.setdefault(index, []).append(PoseSample(frame.pts, pose))
    logger.info("Practice pose: %d of %d hits have a pose", len(found), len(hits))
    return {index: tuple(samples) for index, samples in found.items()}


def stroke_counts(strokes: Mapping[int, PracticeStroke]) -> dict:
    """Counts strokes and sides.

    Args:
        strokes: Hit index to its stroke.

    Returns:
        {"strokes": per stroke name, unknown included; "sides": forehand,
        backhand and "not told"}.
    """
    names = {name: 0 for name in (FOREHAND, BACKHAND, FOREHAND_VOLLEY, BACKHAND_VOLLEY, OVERHEAD)}
    names[UNKNOWN] = 0
    sides = {FOREHAND_SIDE: 0, BACKHAND_SIDE: 0, "not told": 0}
    for stroke in strokes.values():
        names[stroke.label.stroke.value] = names.get(stroke.label.stroke.value, 0) + 1
        sides[stroke.side.value if stroke.side is not None else "not told"] += 1
    return {"strokes": names, "sides": sides}


__all__ = [
    "PracticeStroke",
    "PracticeStrokeClassifier",
    "classify_hit",
    "estimate_poses",
    "side_of_stroke",
    "stroke_counts",
]
