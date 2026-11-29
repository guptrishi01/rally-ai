"""Edge cases of the practice stages: degenerate tracks, fits and placements."""

from __future__ import annotations

import numpy as np

from tracking.ball import BallTrack
from tracking.events import AudioOnsets
from tracking.practice import events as pe
from tracking.practice import ground as g
from tracking.practice import pipeline as pp
from tracking.practice.config import PracticeConfig
from tracking.practice.events import PracticeEvent, SessionEvents
from tracking.practice.player import PlayerFollower
from tracking.provenance import Provenance

from . import practice_scenes as S
from .test_practice_events import _turn
from .test_practice_ground import TAPE, _marks

CONFIG = PracticeConfig()


def test_small_turn_helpers():
    appearance = _turn(pe.APPEARANCE, 0.0, (0, 0), None, (3, 4))
    assert appearance.jump == 5.0
    assert pe._eventful(appearance, 1280.0, CONFIG)
    heard = AudioOnsets(np.array([1.0]), np.array([1.0]))
    assert pe._loudest(heard, 2.0, 1.0) is None
    assert pe._loudest(heard, 2.0, 3.0) is None


def test_two_paths_that_never_meet_are_not_joined():
    ball = S.ball_track(S.simulate("FF"))
    runs = list(ball.observations)
    shifted = [
        pe.BallObservation(**{**o.__dict__, "image_xy": (o.image_xy[0] + 400, o.image_xy[1])})
        for o in runs[23:33]
    ]
    assert pe._junction(runs[10:20], shifted, 1280.0, 1 / 60, CONFIG) is None


def test_of_two_close_turns_the_better_ranked_is_kept():
    weak = _turn(pe.APPEARANCE, 1.0, (0, 0), None, (0, -100), 0.5, 0.5, (0, 100))
    strong = _turn(pe.KINK, 1.05, (0, 0), (0, 400), (0, -900))
    kept = []
    rank = {pe.KINK: 2, pe.JUNCTION: 1, pe.APPEARANCE: 0}
    for turn in (weak, strong):
        if not kept or turn.pts - kept[-1].pts > CONFIG.kink_separation_seconds:
            kept.append(turn)
        elif (rank[turn.kind], turn.jump) > (rank[kept[-1].kind], kept[-1].jump):
            kept[-1] = turn
    assert kept == [strong]
    # And through find_turns: a segment that starts right at a kink keeps the kink.
    scene = S.simulate("FF")
    hidden = [(scene.hits[1] - 0.10, scene.hits[1] - 0.07)]
    turns = pe.find_turns(S.ball_track(scene, hidden=hidden), CONFIG)
    assert len([t for t in turns if abs(t.pts - scene.hits[1]) < 0.1]) == 1


def test_no_wall_is_placed_across_broken_tracking():
    scene = S.simulate("FF")
    track = S.ball_track(scene)
    after = scene.hits[0] + 0.2
    # Past the hit only every seventh frame: no two neighbouring positions.
    thinned = tuple(
        o for i, o in enumerate(track.observations) if o.pts < after or i % 7 == 0
    )
    ball = BallTrack(thinned, (), (), track.frame_numbers, track.frame_pts, track.image_size, "x")
    hit = PracticeEvent(pe.HIT, scene.hits[0], 0.02, None, Provenance.MEASURED, 0.8, (), "")
    assert pe.find_walls([hit], [], ball, None, CONFIG)[0] == []


def test_a_degenerate_fit_is_refused(monkeypatch):
    monkeypatch.setattr(g.cv2, "findHomography", lambda *a: (None, None))
    plane, said = g.plane_from_floor_marks(_marks(TAPE), S.SIZE, 1.0)
    assert plane is None and "no plane fits" in said


def test_place_on_floor_skips_hits_with_no_player_near():
    events = SessionEvents(
        (PracticeEvent("hit", 50.0, 0.02, None, Provenance.MEASURED, 0.8, (), ""),),
        (),
        (PracticeEvent("bounce", 50.5, 0.02, None, Provenance.MEASURED, 0.8, (), ""),),
        (),
        (),
    )
    plane, _ = g.plane_from_floor_marks(_marks(TAPE), S.SIZE, 1.0)
    empty = PlayerFollower("x").finish()
    assert pp.place_on_floor(events, empty, plane, (1280, 720), CONFIG) == ({}, {}, 0)
    assert pp.place_on_floor(events, empty, None, (1280, 720), CONFIG) == ({}, {}, 0)
