"""Tests for following the one practising player and ignoring everyone else."""

from __future__ import annotations

from tracking.players import PersonDetection
from tracking.practice.player import PlayerFollower, PlayerSighting
from tracking.provenance import Provenance

PLAYER = (500.0, 200.0, 700.0, 700.0)
PASSERBY = (50.0, 300.0, 90.0, 400.0)


def _det(box, confidence=0.9):
    return PersonDetection(box, confidence)


def test_the_largest_person_is_the_player_and_others_are_ignored():
    follower = PlayerFollower("fake")
    for step in range(10):
        follower.update(step * 0.2, [_det(PASSERBY), _det(PLAYER)])
    track = follower.finish()
    assert len(track.sightings) == 10
    assert all(s.box == PLAYER for s in track.sightings)
    quality = track.quality()
    assert quality["others_ignored"] == 10 and quality["found"] == 1.0
    assert quality["source"] == "fake" and quality["mean_confidence"] == 0.9


def test_the_followed_player_keeps_priority_over_a_bigger_newcomer():
    follower = PlayerFollower("fake")
    follower.update(0.0, [_det(PLAYER)])
    giant = (800.0, 0.0, 1200.0, 720.0)
    kept = follower.update(0.2, [_det(giant), _det((505.0, 205.0, 705.0, 705.0))])
    assert kept.box == (505.0, 205.0, 705.0, 705.0)


def test_a_small_figure_is_not_taken_when_the_player_steps_out():
    follower = PlayerFollower("fake")
    for step in range(6):
        follower.update(step * 0.2, [_det(PLAYER)])
    # Player gone for longer than lost_seconds; only a passer-by in view.
    assert follower.update(3.0, [_det(PASSERBY)]) is None
    assert follower.update(3.2, []) is None
    assert follower.update(3.4, [_det(PLAYER, 0.05)]) is None  # below the confidence floor
    assert follower.update(3.6, [_det(PLAYER)]).box == PLAYER
    track = follower.finish()
    assert track.ignored == 1
    assert len(track.detector_times) == 10


def test_positions_between_detections_are_interpolated_or_withheld():
    follower = PlayerFollower("fake", max_interpolation_seconds=0.6)
    follower.update(0.0, [_det((0.0, 0.0, 10.0, 10.0))])
    follower.update(0.4, [_det((4.0, 0.0, 14.0, 10.0))])
    follower.update(2.0, [_det((4.0, 0.0, 14.0, 10.0))])
    track = follower.finish()
    middle = track.at(0.2)
    assert middle.provenance is Provenance.INTERPOLATED and middle.box[0] == 2.0
    assert middle.confidence == 0.9 * 0.9
    assert track.at(0.4).provenance is Provenance.MEASURED
    assert track.at(1.0) is None  # gap too long
    assert track.at(-1.0) is None and track.at(9.0) is None
    assert track.boxes_at(1.0) == [] and track.boxes_at(0.0) == [(0.0, 0.0, 10.0, 10.0)]
    assert track.nearest(1.0, 0.5) is None
    assert track.nearest(1.7, 0.5).pts == 2.0
    assert track.nearest(0.2, 0.1).provenance is Provenance.INTERPOLATED


def test_an_empty_track():
    track = PlayerFollower("fake").finish()
    assert track.at(1.0) is None and track.nearest(1.0, 5.0) is None
    assert track.quality() == {
        "detector_frames": 0,
        "found": 0.0,
        "mean_confidence": 0.0,
        "others_ignored": 0,
        "source": "fake",
    }


def test_sighting_geometry():
    sighting = PlayerSighting(0.0, (10.0, 20.0, 30.0, 120.0), 0.9, Provenance.MEASURED)
    assert sighting.height == 100.0 and sighting.feet == (20.0, 120.0)
