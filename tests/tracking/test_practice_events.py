"""Tests for wall-practice events: hits, rebounds, bounces and rallies.

Sessions are flown in 3D and projected through a camera behind the player
(`practice_scenes`), so every expectation is a true event time, not a
number copied from the code under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from tracking.events import AudioOnsets
from tracking.players import PersonDetection
from tracking.practice import events as pe
from tracking.practice.config import PracticeConfig
from tracking.practice.player import PlayerFollower
from tracking.provenance import Provenance

from . import practice_scenes as S

CONFIG = PracticeConfig()


def _close(found, truth, tolerance):
    """Whether every true time has a found time within `tolerance`, one to one."""
    return len(found) == len(truth) and all(
        abs(a - b) <= tolerance for a, b in zip(sorted(found), sorted(truth))
    )


def _run(scene, hidden=None, jitter=0.0, audio=None, config=CONFIG):
    ball = S.ball_track(scene, hidden=hidden, jitter=jitter)
    return pe.detect_practice_events(ball, S.player_track(scene), audio, config)


def test_a_clean_rally_reads_every_hit_rebound_and_bounce():
    scene = S.simulate("FFFF")
    got = _run(scene, jitter=1.0)
    assert _close([h.pts for h in got.hits], scene.hits, 0.03)
    assert _close([b.pts for b in got.bounces], scene.bounces, 0.03)
    assert _close([w.pts for w in got.walls], scene.walls, CONFIG.wall_uncertainty)
    assert [len(r.hits) for r in got.rallies] == [4]
    assert got.rallies[0].ended == "end of range"
    # The first hit has nothing leading into it: it is inferred, not measured.
    assert got.hits[0].provenance is Provenance.INFERRED
    assert all(h.provenance is Provenance.MEASURED for h in got.hits[1:])
    assert all(w.provenance is Provenance.INFERRED for w in got.walls)


def test_volleys_have_no_bounce_before_the_hit():
    scene = S.simulate("FBFB", volley=True)
    got = _run(scene)
    assert _close([h.pts for h in got.hits], scene.hits, 0.03)
    assert _close([b.pts for b in got.bounces], scene.bounces, 0.03)  # only the dead ball's
    # The ball seen turned back upward at its far end is used as the wall itself
    # (the last ball is let bounce, so its rebound is placed, not seen).
    assert all(w.provenance is Provenance.MEASURED for w in got.walls[:3])
    assert got.walls[3].provenance is Provenance.INFERRED
    assert _close([w.pts for w in got.walls], scene.walls, 0.05)


def test_rebounds_are_timed_by_their_sound():
    scene = S.simulate("FBFB", hit_flight=0.8)
    got = _run(scene, audio=S.audio_for(scene))
    assert _close([w.pts for w in got.walls[:3]], scene.walls[:3], 0.01)
    assert all("audio" in w.cues for w in got.walls[:3])
    assert all("audio" in h.cues for h in got.hits)


def test_a_contact_hidden_briefly_is_bridged():
    scene = S.simulate("FBFBF")
    got = _run(scene, hidden=[(h - 0.06, h + 0.06) for h in scene.hits[1:]], jitter=0.5)
    assert _close([h.pts for h in got.hits], scene.hits, 0.03)
    assert {h.provenance for h in got.hits[1:]} == {Provenance.INTERPOLATED}
    assert all("junction" in h.cues for h in got.hits[1:])


def test_a_contact_hidden_longer_is_inferred_and_timed_by_sound_when_heard():
    scene = S.simulate("FBFBF")
    hidden = [(h - 0.15, h + 0.15) for h in scene.hits[1:]]
    silent = _run(scene, hidden=hidden)
    heard = _run(scene, hidden=hidden, audio=S.audio_for(scene, walls=False))
    for got in (silent, heard):
        assert len(got.hits) == 5
        assert {h.provenance for h in got.hits} == {Provenance.INFERRED}
    # Without sound the time is when the ball was seen again: late, and said so.
    for hit, true in zip(silent.hits[1:], scene.hits[1:]):
        assert 0.1 < hit.pts - true < 0.2
        assert hit.time_uncertainty >= 0.25
        assert "late" in hit.reason
    assert _close([h.pts for h in heard.hits], scene.hits, 0.01)
    assert all("audio" in h.cues for h in heard.hits)


def test_a_long_unseen_stretch_is_not_explained_away():
    scene = S.simulate("FBFBF")
    got = _run(scene, hidden=[(h - 0.4, h + 0.4) for h in scene.hits[1:]])
    assert len(got.hits) == 1
    assert any("reappeared (after" in u.reason for u in got.unclassified)


def test_rallies_split_at_a_pause():
    scene = S.simulate("FFF FF", pause=3.0)
    got = _run(scene)
    assert [len(r.hits) for r in got.rallies] == [3, 2]
    assert got.rallies[0].ended == "gap between hits"
    assert got.rallies[0].end >= got.hits[2].pts


def test_without_the_player_no_hit_is_claimed():
    scene = S.simulate("FF")
    ball = S.ball_track(scene)
    empty = PlayerFollower("nobody").finish()
    got = pe.detect_practice_events(ball, empty, None, CONFIG)
    assert got.hits == () and got.rallies == ()
    assert any("player was not found" in u.reason for u in got.unclassified)
    assert all("hit" not in b.reason for b in got.bounces)


def _turn(kind, pts, xy, before, after, gap=0.0, gap_start=None, prior=None):
    return pe._Turn(
        pts=pts,
        xy=np.array(xy, dtype=float),
        before=None if before is None else np.array(before, dtype=float),
        after=np.array(after, dtype=float),
        kind=kind,
        gap=gap,
        gap_start=gap_start,
        prior=None if prior is None else np.array(prior, dtype=float),
    )


def _standing(times=(0.0, 10.0)):
    follower = PlayerFollower("fake")
    for moment in np.arange(times[0], times[1], 0.1):
        follower.update(float(moment), [PersonDetection((600, 300, 700, 650), 0.9)])
    return follower.finish()


def test_reading_turns_names_every_reason():
    player = _standing()
    turns = [
        # Vanished coming back, reappeared going fast to the wall, far from the player.
        _turn(pe.APPEARANCE, 1.0, (200, 200), None, (0, -900), 0.5, 0.5, (0, 400)),
        # At the player but leaving slowly: neither a hit nor a bounce.
        _turn(pe.KINK, 2.0, (650, 500), (0, -100), (0, -150)),
        # A ball coming back pushed up slowly: a bounce.
        _turn(pe.KINK, 2.8, (650, 500), (0, 400), (0, -100)),
        # Two hit-like turns 0.2s apart: the later is the hit.
        _turn(pe.KINK, 3.0, (650, 500), (600, -100), (0, -900)),
        _turn(pe.KINK, 3.2, (650, 500), (0, 400), (0, -900)),
        # Away from the player and going nowhere in particular.
        _turn(pe.KINK, 4.0, (100, 100), (500, 0), (-500, 0)),
        # The player is not around at 12s.
        _turn(pe.KINK, 12.0, (100, 100), (500, 0), (-500, 0)),
        # First sight of the ball, moving down: nothing to read.
        _turn(pe.APPEARANCE, 13.0, (100, 100), None, (0, 300), float("inf")),
    ]
    hits, bounces, unclassified = pe.read_turns(turns, player, None, CONFIG, 1280.0)
    assert [h.pts for h in hits] == [pytest.approx(0.75), 3.2]
    assert hits[0].provenance is Provenance.INFERRED and hits[0].image_xy is None
    assert "time not seen" in hits[0].reason
    reasons = [u.reason for u in unclassified]
    assert "at the player, but the ball left too slowly for a hit" in reasons
    assert any("a turn just after it was taken as the hit" in r for r in reasons)
    assert "not a hit or a bounce" in reasons
    assert any("player was not found" in r for r in reasons)
    assert any("first sight of the ball" in r for r in reasons)
    assert [b.pts for b in bounces] == [2.8]

    # The same "returned" hit, heard: timed by the loudest onset in the gap.
    audio = AudioOnsets(np.array([0.6, 0.8]), np.array([1.0, 2.0]))
    hits, _, _ = pe.read_turns(turns[:1], player, audio, CONFIG, 1280.0)
    assert hits[0].pts == 0.8 and hits[0].audio_strength == 2.0 and "audio" in hits[0].cues


def test_bounce_shape_and_direction():
    floor = 50.0
    assert pe._bounce_shape(_turn(pe.KINK, 0, (0, 0), (10, 400), (20, -100)), floor, CONFIG)
    assert not pe._bounce_shape(_turn(pe.KINK, 0, (0, 0), (600, 400), (-600, -100)), floor, CONFIG)
    assert not pe._bounce_shape(_turn(pe.APPEARANCE, 0, (0, 0), None, (0, -100)), floor, CONFIG)
    assert pe._direction(None, floor) == 0
    assert pe._direction(np.array([0.0, 10.0]), floor) == 0


def test_find_turns_keeps_the_sharpest_of_close_turns():
    scene = S.simulate("FF")
    turns = pe.find_turns(S.ball_track(scene), CONFIG)
    times = [t.pts for t in turns]
    assert all(b - a > CONFIG.kink_separation_seconds for a, b in zip(times, times[1:]))
    assert pe.find_turns(S.ball_track(S.Scene(np.zeros(1), np.full((1, 3), np.nan)))) == []


def test_a_wall_needs_the_flight_followed():
    scene = S.simulate("FF")
    ball = S.ball_track(scene, hidden=[(scene.hits[0] + 0.1, 99.0)])
    hit = pe.PracticeEvent(pe.HIT, scene.hits[0], 0.02, None, Provenance.MEASURED, 0.8, (), "")
    walls, _ = pe.find_walls([hit], [], ball, None, CONFIG)
    assert walls == []
    # A track lost on its way to the wall (slowest at its very end) gives none either.
    lost = S.ball_track(scene, hidden=[(scene.walls[0] - 0.25, 99.0)])
    assert pe.find_walls([hit], [], lost, None, CONFIG)[0] == []


def test_confirm_retimes_only_a_vague_event():
    audio = AudioOnsets(np.array([1.03]), np.array([1.5]))
    sharp = pe.PracticeEvent(pe.HIT, 1.0, 0.02, None, Provenance.MEASURED, 0.8, ("kink",), "")
    vague = pe.PracticeEvent(pe.HIT, 1.0, 0.2, None, Provenance.INFERRED, 0.4, ("returned",), "")
    assert pe._confirm(sharp, audio, CONFIG).pts == 1.0
    moved = pe._confirm(vague, audio, CONFIG)
    assert moved.pts == 1.03 and moved.time_uncertainty == 0.02 and moved.cues[-1] == "audio"
    assert pe._confirm(sharp, None, CONFIG) is sharp
    assert pe._confirm(moved, audio, CONFIG) is moved
    assert pe._confirm(sharp, AudioOnsets(np.array([5.0]), np.array([1.0])), CONFIG) is sharp


def test_deduplicate_keeps_the_better_supported():
    one = pe.PracticeEvent(pe.HIT, 1.0, 0.02, None, Provenance.INFERRED, 0.4, (), "")
    two = pe.PracticeEvent(pe.HIT, 1.1, 0.02, None, Provenance.MEASURED, 0.8, (), "")
    assert pe._deduplicate([one, two], 0.4) == [two]
    assert pe._deduplicate([two, one], 0.4) == [two]


def test_build_rallies_ends_at_a_lost_ball():
    scene = S.simulate("FFFF")
    ball = S.ball_track(scene, hidden=[(scene.hits[1] + 0.05, scene.hits[2] - 0.05)])
    hits = [
        pe.PracticeEvent(pe.HIT, t, 0.02, None, Provenance.MEASURED, 0.8, (), "")
        for t in scene.hits
    ]
    config = PracticeConfig(lost_seconds=1.0)
    rallies = pe.build_rallies(hits, ball, config, end=100.0)
    assert [len(r.hits) for r in rallies] == [2, 2]
    assert rallies[0].ended == "ball lost"
    assert rallies[-1].ended == "ball lost"  # the range runs on long after
    assert pe.build_rallies([], ball, config, 10.0) == ()


def test_serialisation():
    event = pe.PracticeEvent(
        pe.HIT, 1.23456, 0.02, (1.04, 2.06), Provenance.MEASURED, 0.8123, ("kink",), "r", 1.23456
    )
    assert event.to_dict() == {
        "kind": "hit",
        "pts": 1.2346,
        "time_uncertainty": 0.02,
        "image_xy": [1.0, 2.1],
        "provenance": "measured",
        "confidence": 0.812,
        "cues": ["kink"],
        "reason": "r",
        "audio_strength": 1.235,
    }
    assert pe.Unclassified(1.0, (1.0, 2.0), "why").to_dict()["reason"] == "why"
    rally = pe.Rally(0, (0, 1), 1.0, 2.0, "ball lost").to_dict()
    assert rally["hits"] == 2 and rally["hit_indexes"] == [0, 1]
