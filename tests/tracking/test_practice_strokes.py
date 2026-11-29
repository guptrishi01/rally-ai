"""Tests for naming wall-practice strokes through the `StrokeClassifier` seam."""

from __future__ import annotations

import numpy as np

from tracking.config import StrokeConfig
from tracking.events import HitEvent
from tracking.players import NEAR, PersonDetection
from tracking.practice import strokes as ps
from tracking.practice.player import PlayerFollower
from tracking.provenance import Provenance, Tagged
from tracking.strokes import (
    BACKHAND,
    BACKHAND_VOLLEY,
    FOREHAND,
    FOREHAND_VOLLEY,
    OVERHEAD,
    UNKNOWN,
    HitContext,
    Pose,
    PoseSample,
    RuleStrokeClassifier,
    StrokeClassifier,
    StrokeLabel,
)
from tracking.video import VideoFrame

BOX = (500.0, 200.0, 600.0, 600.0)  # 400px tall, centre x = 550


def _hit(x=650.0, y=450.0, provenance=Provenance.MEASURED):
    return HitEvent(
        pts=1.0,
        time_uncertainty=0.02,
        side=NEAR,
        player="A",
        zone=None,
        position=None,
        position_provenance=None,
        foot_clipped=False,
        image_xy=None if x is None else (x, y),
        confidence=0.8,
        provenance=provenance,
        cues=("kink",),
    )


def _context(hit=None, bounced=True, box=BOX, poses=(), hand="right"):
    return HitContext(
        index=0,
        hit=hit or _hit(),
        rival_quiet_before=0.8,
        watched_before=10.0,
        bounced_before=bounced,
        box=box,
        poses=poses,
        handedness=hand,
    )


def _pose(wrist_x, wrist_y=420.0, pts=0.95, sure=0.9):
    keypoints = np.zeros((17, 2))
    confidence = np.full(17, sure)
    keypoints[0] = (550, 230)  # nose
    keypoints[5], keypoints[6] = (530, 280), (570, 280)  # shoulders
    keypoints[11], keypoints[12] = (535, 400), (565, 400)  # hips
    keypoints[9] = keypoints[10] = (wrist_x, wrist_y)  # both wrists
    return PoseSample(pts, Pose(keypoints, confidence))


CLASSIFIER = ps.PracticeStrokeClassifier()


def test_it_is_a_stroke_classifier():
    assert isinstance(CLASSIFIER, StrokeClassifier)
    assert CLASSIFIER.classify(_context()).stroke.value == FOREHAND


def test_ball_on_the_right_is_a_forehand_for_a_right_hander_and_a_backhand_for_a_left():
    right = CLASSIFIER.classify_practice(_context(), flight_seen=False)
    assert right.label.stroke.value == FOREHAND
    assert right.label.stroke.provenance is Provenance.MEASURED
    assert right.side.value == ps.FOREHAND_SIDE
    left = CLASSIFIER.classify_practice(_context(hand="left"), flight_seen=False)
    assert left.label.stroke.value == BACKHAND and left.side.value == ps.BACKHAND_SIDE
    other = CLASSIFIER.classify_practice(_context(_hit(x=450.0)), flight_seen=False)
    assert other.label.stroke.value == BACKHAND


def test_no_bounce_seen_is_a_volley_only_when_the_ball_was_followed():
    volley = CLASSIFIER.classify_practice(_context(bounced=False), flight_seen=True)
    assert volley.label.stroke.value == FOREHAND_VOLLEY
    assert volley.label.stroke.provenance is Provenance.INFERRED
    back = CLASSIFIER.classify_practice(_context(_hit(x=450.0), bounced=False), flight_seen=True)
    assert back.label.stroke.value == BACKHAND_VOLLEY
    unsure = CLASSIFIER.classify_practice(_context(bounced=False), flight_seen=False)
    assert unsure.label.stroke.value == UNKNOWN
    assert unsure.side.value == ps.FOREHAND_SIDE  # the side is still told
    assert "groundstroke or volley is not said" in unsure.label.reason


def test_overhead_and_unseen_sides():
    over = CLASSIFIER.classify_practice(_context(_hit(y=205.0)), flight_seen=False)
    assert over.label.stroke.value == OVERHEAD and over.side is None
    middle = CLASSIFIER.classify_practice(_context(_hit(x=552.0)), flight_seen=False)
    assert middle.label.stroke.value == UNKNOWN and middle.side is None
    inferred = _hit(provenance=Provenance.INFERRED)
    assert CLASSIFIER.classify(_context(inferred)).stroke.value == UNKNOWN
    assert CLASSIFIER.classify(_context(_hit(x=None))).stroke.value == UNKNOWN
    assert CLASSIFIER.classify(_context(box=None)).stroke.value == UNKNOWN


def test_pose_supports_disagrees_or_stands_alone():
    agree = CLASSIFIER.classify_practice(_context(poses=(_pose(640),)), False)
    assert agree.label.stroke.confidence == 0.8 and agree.label.pose_used
    disagree = CLASSIFIER.classify_practice(_context(poses=(_pose(450),)), False)
    assert disagree.label.stroke.value == FOREHAND and disagree.label.stroke.confidence == 0.5
    alone = CLASSIFIER.classify_practice(_context(_hit(x=None), poses=(_pose(450),)), False)
    assert alone.label.stroke.value == BACKHAND and alone.label.stroke.confidence == 0.55
    # A wrist above the head is an overhead, by the pose.
    high = CLASSIFIER.classify_practice(_context(_hit(x=None), poses=(_pose(560, 150),)), False)
    assert high.label.stroke.value == OVERHEAD and "pose" in high.label.reason
    # Unsure keypoints, or a pose only after contact, say nothing.
    faint = CLASSIFIER.classify_practice(_context(_hit(x=None), poses=(_pose(450, sure=0.1),)), 0)
    assert faint.label.stroke.value == UNKNOWN
    late = CLASSIFIER.classify_practice(_context(_hit(x=None), poses=(_pose(450, pts=1.2),)), 0)
    assert late.label.stroke.value == UNKNOWN
    # Without hips the torso is guessed from the box; without a nose, from the shoulders.
    sample = _pose(450)
    sample.pose.confidence[[0, 11, 12]] = 0.0
    guessed = CLASSIFIER.classify_practice(_context(_hit(x=None), poses=(sample,)), False)
    assert guessed.label.stroke.value == BACKHAND


def test_too_unsure_falls_back_to_unknown_without_a_side():
    strict = ps.PracticeStrokeClassifier(StrokeConfig(min_confidence=0.9))
    result = strict.classify_practice(_context(), False)
    assert result.label.stroke.value == UNKNOWN and result.side is None
    assert "too unsure" in result.label.reason


def test_any_classifier_can_be_plugged_in():
    rule = ps.classify_hit(RuleStrokeClassifier(), _context(), True)
    # The match rules need a court position, which a wall session never offers.
    assert rule.label.stroke.value == UNKNOWN and rule.side is None
    practice = ps.classify_hit(CLASSIFIER, _context(bounced=False), True)
    assert practice.label.stroke.value == FOREHAND_VOLLEY

    class Always:
        name = "always-backhand-volley"

        def classify(self, context):
            return StrokeLabel(
                context.index, Tagged(BACKHAND_VOLLEY, Provenance.MEASURED, 0.7, self.name),
                None, "fixed",
            )

    fixed = ps.classify_hit(Always(), _context(), False)
    assert fixed.side.value == ps.BACKHAND_SIDE and fixed.side.confidence == 0.7
    assert fixed.to_dict()["side"]["value"] == "backhand"


def test_side_of_stroke():
    def label(name):
        return StrokeLabel(0, Tagged(name, Provenance.MEASURED, 0.6, "x"), None, "")

    assert ps.side_of_stroke(label(FOREHAND)).value == "forehand"
    assert ps.side_of_stroke(label(FOREHAND_VOLLEY)).value == "forehand"
    assert ps.side_of_stroke(label(BACKHAND)).value == "backhand"
    assert ps.side_of_stroke(label(OVERHEAD)) is None


class CountingPose:
    name = "fake-pose"

    def __init__(self):
        self.calls = 0

    def estimate(self, image, box):
        self.calls += 1
        return None if self.calls == 1 else _pose(640).pose


def test_estimate_poses_looks_only_near_each_hit():
    follower = PlayerFollower("fake")
    for moment in np.arange(0.0, 3.3, 0.1):
        # From 2.5s on the player is too small in the picture to be posed.
        box = BOX if moment < 2.5 else (500.0, 590.0, 510.0, 600.0)
        follower.update(float(moment), [PersonDetection(box, 0.9)])
    player = follower.finish()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    frames = [VideoFrame(float(t), image) for t in np.arange(0.0, 3.3, 1 / 60)]
    estimator = CountingPose()
    found = ps.estimate_poses(frames, [(0, 1.0), (1, 3.0)], player, estimator, StrokeConfig())
    assert set(found) == {0}
    assert 1 <= len(found[0]) <= StrokeConfig().pose_frames
    assert all(0.69 <= s.pts <= 1.11 for s in found[0])


def test_stroke_counts():
    named = CLASSIFIER.classify_practice(_context(), False)
    unsure = CLASSIFIER.classify_practice(_context(bounced=False), False)
    blind = CLASSIFIER.classify_practice(_context(_hit(x=552.0)), False)
    counts = ps.stroke_counts({0: named, 1: unsure, 2: blind})
    assert counts["strokes"][FOREHAND] == 1 and counts["strokes"][UNKNOWN] == 2
    assert counts["sides"] == {"forehand": 2, "backhand": 0, "not told": 1}
